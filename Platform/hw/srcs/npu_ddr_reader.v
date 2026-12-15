// npu_ddr_reader: the DDR read port of the engines and drain hooks, shared
// through npu_engines.v.
//
// Purpose: an engine asks for `beats` (1..256) consecutive 32-bit words at
// a 4-byte aligned DDR address and gets them back as a stream of beats,
// in order. MAP's table (64 beats), the residual's ADD block (515 beats in
// three requests), GATHER's embedding rows and the LayerNorm block all
// come through here. The FC's bias and weight stream keeps its own reader
// (npu_fc_reader); the two never have reads on the bus at the same time
// (NPU.v: allow_i, and an FC starts only when this reader is idle).
//
// Interface:
//   clear_i       one cycle at the start of every op (RUN): empties the
//                 FIFO and drops the pending request. Beats of an earlier
//                 op that are still on the bus (after a timeout) are
//                 counted and thrown away when they arrive.
//   abort_i       the NPU timeout: stop issuing reads.
//   allow_i       the FC reader is idle; a request is only taken then.
//   req_valid_i   a request: req_addr_i, req_beats_i (1..256). Held until
//   req_ack_o     the cycle it is taken. One request at a time: the next
//                 one is taken after the last burst of this one is issued.
//   beat_valid_o  beat_data_o is the next beat (the FIFO head);
//   beat_pop_i    the engine takes it this cycle (may stay high: one beat
//                 a cycle).
//   idle_o        nothing pending and nothing on the bus.
//   AXI: araddr_o / arlen_o / arvalid_o / arready_i, and rvalid_i /
//        rdata_i, which NPU.v routes here only while the FC reader is
//        idle.
//
// How it issues (same rules as npu_fc_reader): bursts of at most
// BURST beats ending at a BURST-beat aligned address (no 4 KB crossing),
// issued only when the FIFO has room for all their beats, so RREADY can
// stay high. DEPTH / BURST reads in flight cover the 48-cycle latency at
// one beat a cycle. The FIFO is LUT RAM.
//
// Only the FSM and handshake bits use rst_n.
module npu_ddr_reader #(
  parameter BURST = 16,   // Beats per read request, power of 2, 2..128.
  parameter DEPTH = 64    // FIFO entries, power of 2, 2 * BURST..256.
) (
  input             clk,
  input             rst_n,

  input             clear_i,
  input             abort_i,
  input             allow_i,

  input             req_valid_i,
  input      [31:0] req_addr_i,
  input      [8:0]  req_beats_i,
  output            req_ack_o,

  output            beat_valid_o,
  output     [31:0] beat_data_o,
  input             beat_pop_i,
  output            idle_o,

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
  reg        active_r;    // A request has beats left to issue.
  reg [31:0] ptr_r;       // Next beat address.
  reg [8:0]  left_r;      // Beats left to issue.

  // The next burst: up to the next BURST-aligned beat or the request's end.
  wire [BW:0] to_boundary = BURST - ptr_r[BW+1:2];
  wire [8:0]  boundary_len = {{(8-BW){1'b0}}, to_boundary};
  wire [8:0]  next_len = (left_r < boundary_len) ? left_r : boundary_len;

  reg  [AW:0] space_r;    // FIFO entries neither filled nor promised.
  wire can_issue = active_r && !abort_i && !clear_i &&
                   (!arvalid_o || arready_i) &&
                   {{(8-AW){1'b0}}, space_r} >= next_len;
  wire ar_fire = arvalid_o && arready_i;

  assign req_ack_o = req_valid_i && !active_r && allow_i && !clear_i &&
                     !abort_i;

  // Beats on the bus: requested and not yet arrived. drop_r of them belong
  // to an op before the last clear_i and are thrown away.
  reg  [9:0] inflight_r;
  reg  [9:0] drop_r;
  wire       dropping = drop_r != 10'd0;
  wire       push = rvalid_i && !dropping;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      arvalid_o  <= 1'b0;
      active_r   <= 1'b0;
      inflight_r <= 10'd0;
      drop_r     <= 10'd0;
    end else begin
      if (ar_fire) arvalid_o <= 1'b0;
      if (can_issue) arvalid_o <= 1'b1;
      if (clear_i || abort_i) begin
        active_r <= 1'b0;
      end else if (req_ack_o) begin
        active_r <= req_beats_i != 9'd0;
      end else if (can_issue && next_len == left_r) begin
        active_r <= 1'b0;   // The request's last burst.
      end
      inflight_r <= inflight_r +
                    (can_issue ? {1'b0, next_len} : 10'd0) -
                    {9'd0, rvalid_i};
      if (clear_i) begin
        // Everything on the bus now (minus a beat arriving this cycle)
        // belongs to the op before.
        drop_r <= inflight_r - {9'd0, rvalid_i};
      end else if (rvalid_i && dropping) begin
        drop_r <= drop_r - 10'd1;
      end
    end
  end

  always @(posedge clk) begin
    if (req_ack_o) begin
      ptr_r  <= req_addr_i;
      left_r <= req_beats_i;
    end else if (can_issue) begin
      araddr_o <= ptr_r;
      arlen_o  <= next_len[7:0] - 8'd1;
      ptr_r    <= ptr_r + {21'd0, next_len, 2'b00};
      left_r   <= left_r - next_len;
    end
  end

  // ---------------------------------------------------------- the FIFO
  reg [31:0]   fifo_mem [0:DEPTH-1];
  reg [AW-1:0] wr_ptr_r;
  reg [AW-1:0] rd_ptr_r;
  reg [AW:0]   count_r;
  wire         pop = beat_pop_i && count_r != {(AW+1){1'b0}};

  always @(posedge clk) begin
    if (push) fifo_mem[wr_ptr_r] <= rdata_i;
  end

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      count_r <= {(AW+1){1'b0}};
      space_r <= FIFO_FREE;
    end else if (clear_i) begin
      count_r <= {(AW+1){1'b0}};
      space_r <= FIFO_FREE;
    end else begin
      count_r <= count_r + {{AW{1'b0}}, push} - {{AW{1'b0}}, pop};
      space_r <= space_r - (can_issue ? next_len[AW:0] : {(AW+1){1'b0}}) +
                 {{AW{1'b0}}, pop};
    end
  end

  always @(posedge clk) begin
    if (clear_i) begin
      wr_ptr_r <= {AW{1'b0}};
      rd_ptr_r <= {AW{1'b0}};
    end else begin
      if (push) wr_ptr_r <= wr_ptr_r + 1'b1;
      if (pop) rd_ptr_r <= rd_ptr_r + 1'b1;
    end
  end

  assign beat_valid_o = count_r != {(AW+1){1'b0}};
  assign beat_data_o  = fifo_mem[rd_ptr_r];
  assign idle_o       = inflight_r == 10'd0 && !arvalid_o && !active_r;

endmodule
