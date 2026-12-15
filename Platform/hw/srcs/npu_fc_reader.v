// npu_fc_reader: the AXI read master that streams an FC's bias and weights
// from DDR.
//
// Purpose: turns one FC (bias address, weight address, rows, beats per row,
// the beats of a row to read) into one stream of 32-bit beats, in this
// order:
//   bias[0], the read beats of row 0, bias[1], the read beats of row 1, ...
// Weights are [rows][K] row-major: beat j of row r is at weight_addr +
// r * K + 4j; bias[r] is the int32 at bias_addr + 4r.
//
// Which beats of a row: npu_fc_runs' list of runs, the same for
// every row. A dense FC has one run, beats 0 .. beats - 1, and reads exactly
// every beat of the row. A sparse FC reads its runs of live beats
// and sends no read request for the beats between runs; a row with no run
// is its bias beat alone.
//
// Interface:
//   start_i       one cycle: latch the addresses and counts, start reading.
//                 Only allowed while idle_o; the run list must be ready.
//   abort_i       stop issuing reads (the NPU timeout); beats still on the
//                 bus are accepted and dropped at the next start.
//   runs_i        the number of runs of a row (npu_fc_runs), stable for
//                 the op.
//   run_o         the run this reader loads next; run_first_i / run_last_i
//                 are its first and last beat (the list's port A).
//   beat_valid_o  beat_data_o holds the next beat (a FIFO head).
//   beat_pop_i    the consumer takes it this cycle.
//   idle_o        no read in flight: start_i may come.
//
// How it keeps the bus busy (measured: long bursts give one beat per cycle;
// at most 19 reads in flight, at least 3.15 cycles per read request):
//   - reads are bursts of at most BURST beats that end at a BURST-beat
//     aligned address or at the end of a run, so no burst crosses a 4 KB
//     boundary (BURST * 4 must divide 4096);
//   - a read is only issued when the FIFO has room for all its beats
//     (space_r counts free entries minus beats in flight), so RREADY can
//     stay high (only reads that will certainly be consumed are issued);
//   - FIFO = DEPTH entries of LUT RAM: DEPTH / BURST reads in flight cover
//     the 48-cycle read latency.
//   Bias beats are their own one-beat reads, issued in stream order.
//
// Only the FSM and handshake bits use rst_n (ARVALID, the in-flight count,
// the FIFO pointers' validity through the count).
module npu_fc_reader #(
  parameter BURST = 32,   // Beats per read request, power of 2, <= 256.
  parameter DEPTH = 128,  // FIFO entries, power of 2, >= 2 * BURST.
  parameter SLOTS = 128   // npu_fc_runs' list length.
) (
  input             clk,
  input             rst_n,

  input             start_i,
  input             abort_i,
  input      [31:0] bias_addr_i,
  input      [31:0] weight_addr_i,
  input      [11:0] rows_i,
  input      [9:0]  beats_i,
  input      [$clog2(SLOTS):0]   runs_i,
  output     [$clog2(SLOTS)-1:0] run_o,
  input      [8:0]  run_first_i,
  input      [8:0]  run_last_i,

  output            beat_valid_o,
  output     [31:0] beat_data_o,
  input             beat_pop_i,
  output            idle_o,

  // AXI4 read address and data channels of M_AXI.
  output reg [31:0] araddr_o,
  output reg [7:0]  arlen_o,
  output reg        arvalid_o,
  input             arready_i,
  input      [31:0] rdata_i,
  input             rvalid_i
);

  localparam AW = $clog2(DEPTH);
  localparam BW = $clog2(BURST);
  localparam [AW:0] FIFO_FREE = DEPTH;

  // ------------------------------------------------------- request side
  // The segment generator walks bias(0), the runs of row 0, bias(1), ...
  // and cuts each run into bursts. The current run is beats seg_beat_r ..
  // seg_last_r of the row that starts at row_ptr_r; run_next_r is the next
  // run of the row (the list is read at it, so loading a run costs no cycle).
  localparam SW = $clog2(SLOTS);

  reg        active_r;      // Segments left to issue.
  reg        in_bias_r;     // The current segment is a bias beat.
  reg [11:0] rows_left_r;   // Rows whose segments are not all issued.
  reg [31:0] bias_ptr_r;
  reg [31:0] row_ptr_r;     // DDR address of beat 0 of the current row.
  reg [9:0]  beats_r;
  reg [8:0]  seg_beat_r;    // Next beat of the current run to request.
  reg [8:0]  seg_last_r;    // Last beat of the current run.
  reg [SW:0] run_next_r;

  assign run_o = run_next_r[SW-1:0];

  // Length of the next weight burst: up to the next BURST-aligned beat
  // address or the end of the run, whichever comes first.
  wire [31:0] seg_addr = row_ptr_r + {21'd0, seg_beat_r, 2'b00};
  wire [BW:0] to_boundary = BURST - seg_addr[BW+1:2];
  wire [9:0]  boundary_len = {{(9-BW){1'b0}}, to_boundary};
  wire [9:0]  seg_left = {1'b0, seg_last_r} - {1'b0, seg_beat_r} + 10'd1;
  wire [9:0]  weight_len = (seg_left < boundary_len) ? seg_left
                                                      : boundary_len;
  wire        seg_end = weight_len == seg_left;  // The run's last burst.
  wire        no_runs = runs_i == {(SW+1){1'b0}};
  wire        last_run = run_next_r == runs_i;   // No run after this one.
  // This request ends the row: a bias with no run after it, or the last
  // burst of the last run.
  wire        row_end = in_bias_r ? no_runs : (seg_end && last_run);
  wire [9:0]  next_len = in_bias_r ? 10'd1 : weight_len;

  reg [AW:0] space_r;   // FIFO entries neither filled nor promised.
  wire can_issue = active_r && !abort_i && (!arvalid_o || arready_i) &&
                   {{(9-AW){1'b0}}, space_r} >= next_len;
  wire ar_fire = arvalid_o && arready_i;

  // In-flight beats, for idle_o: counted up per request, down per beat.
  reg [AW:0] inflight_r;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      arvalid_o  <= 1'b0;
      active_r   <= 1'b0;
      inflight_r <= {(AW+1){1'b0}};
    end else begin
      if (ar_fire) arvalid_o <= 1'b0;
      if (can_issue) arvalid_o <= 1'b1;
      if (abort_i) begin
        active_r <= 1'b0;
      end else if (start_i) begin
        active_r <= (rows_i != 12'd0) && (beats_i != 10'd0);
      end else if (can_issue && row_end && rows_left_r == 12'd1) begin
        active_r <= 1'b0;   // The last request of the last row.
      end
      inflight_r <= inflight_r + (can_issue ? next_len[AW:0] : {(AW+1){1'b0}})
                    - {{AW{1'b0}}, rvalid_i};
    end
  end

  always @(posedge clk) begin
    if (start_i) begin
      in_bias_r   <= 1'b1;
      rows_left_r <= rows_i;
      bias_ptr_r  <= bias_addr_i;
      row_ptr_r   <= weight_addr_i;
      beats_r     <= beats_i;
      run_next_r  <= {(SW+1){1'b0}};
    end else if (can_issue) begin
      if (in_bias_r) begin
        araddr_o   <= bias_ptr_r;
        arlen_o    <= 8'd0;
        bias_ptr_r <= bias_ptr_r + 32'd4;
        if (!no_runs) begin
          // Load run 0 of the row.
          in_bias_r  <= 1'b0;
          seg_beat_r <= run_first_i;
          seg_last_r <= run_last_i;
          run_next_r <= run_next_r + 1'b1;
        end
      end else begin
        araddr_o <= seg_addr;
        arlen_o  <= weight_len[7:0] - 8'd1;
        if (!seg_end) begin
          seg_beat_r <= seg_beat_r + weight_len[8:0];
        end else if (!last_run) begin
          // Load the row's next run.
          seg_beat_r <= run_first_i;
          seg_last_r <= run_last_i;
          run_next_r <= run_next_r + 1'b1;
        end
      end
      if (row_end) begin
        in_bias_r   <= 1'b1;
        rows_left_r <= rows_left_r - 12'd1;
        row_ptr_r   <= row_ptr_r + {20'd0, beats_r, 2'b00};
        run_next_r  <= {(SW+1){1'b0}};
      end
    end
  end

  // ---------------------------------------------------------- the FIFO
  // Distributed RAM: one write port (R channel), asynchronous read.
  reg [31:0] fifo_mem [0:DEPTH-1];
  reg [AW-1:0] wr_ptr_r;
  reg [AW-1:0] rd_ptr_r;
  reg [AW:0]   count_r;

  always @(posedge clk) begin
    if (rvalid_i) fifo_mem[wr_ptr_r] <= rdata_i;
  end

  // Pointers and count: the count says whether the head is valid, so it is
  // a handshake bit with a reset; the pointers are reloaded by start_i.
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      count_r <= {(AW+1){1'b0}};
      space_r <= FIFO_FREE;
    end else if (start_i) begin
      count_r <= {(AW+1){1'b0}};
      space_r <= FIFO_FREE;
    end else begin
      count_r <= count_r + {{AW{1'b0}}, rvalid_i} -
                 {{AW{1'b0}}, beat_pop_i};
      space_r <= space_r - (can_issue ? next_len[AW:0] : {(AW+1){1'b0}}) +
                 {{AW{1'b0}}, beat_pop_i};
    end
  end

  always @(posedge clk) begin
    if (start_i) begin
      wr_ptr_r <= {AW{1'b0}};
      rd_ptr_r <= {AW{1'b0}};
    end else begin
      if (rvalid_i) wr_ptr_r <= wr_ptr_r + 1'b1;
      if (beat_pop_i) rd_ptr_r <= rd_ptr_r + 1'b1;
    end
  end

  assign beat_valid_o = count_r != {(AW+1){1'b0}};
  assign beat_data_o  = fifo_mem[rd_ptr_r];
  assign idle_o       = inflight_r == {(AW+1){1'b0}} && !arvalid_o &&
                        !active_r;

endmodule
