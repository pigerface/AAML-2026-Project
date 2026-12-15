`timescale 1ns / 1ps
// npu_fc_runs: which weight beats of each row an FC reads (kFcSparse,
// the sparse FFN output FC).
//
// Purpose
//   Every row of an FC reads the same beats. A dense FC reads beats
//   0 .. beats - 1. A sparse FC reads only its live beats: beat j is dead
//   when zero[4j .. 4j + 3] (npu_zero_map) are all set. Live beats in a row
//   form runs; two runs with at most one dead beat between them are merged
//   into one, because one more beat costs less than one more read request
//   (merge gap 1, picked with a cycle model). The dead beat inside a merged
//   run is read and dropped by the consumer.
//
//   At the start of the FC this module writes that plan once as a list of
//   runs (first and last beat of each), which the reader (npu_fc_reader,
//   port A) and the consumer in NPU.v (port B) walk for every row, and a
//   live map, which tells the consumer which beats it read are live.
//
//   Example, 12 beats, D = dead:
//     beat   0 1 2 3 4 5 6 7 8 9 10 11
//            L L D L D D L L D D D  L
//     runs   {0, 3} {6, 7} {11, 11}: beat 2 is merged, beats 4-5 are not.
//
// Interface
//   start_i      the start cycle of a RUN kOpFc. sparse_i (kFcSparse) and
//                beats_i (K / 4, 1..512) are sampled with it.
//   ready_o      the list is complete. Dense: from the next cycle on.
//                Sparse: beats_i + 3 cycles after start_i (one zero-map
//                beat a cycle, plus any wait for zm_busy_i), hidden under
//                the residual prologue of the FFN output FC.
//   zm_beat_o, zm_dead_i, zm_busy_i
//                the zero map's read port; zm_dead_i belongs to the beat
//                zm_beat_o gave one cycle earlier. The scan waits while
//                zm_busy_i (the map is being cleared after a RESET).
//   runs_o       the number of runs (0: no live beat, every row is empty).
//   last_o       the last beat a row reads (the last beat of the last run).
//   a_run_i, a_first_o, a_last_o
//   b_run_i, b_first_o, b_last_o
//                two read ports of the list: run a_run_i (b_run_i) goes
//                from beat a_first_o to a_last_o (b_first_o, b_last_o).
//                Port A shares the RAM's write address, so it is valid only
//                while ready_o.
//   live_beat_i, live_o
//                live_o: beat live_beat_i is live (always 1 for a dense FC).
//                Valid while ready_o.
//
// The list has SLOTS runs. A row of 512 beats can have 171 merged runs
// (live, dead, dead, ...); real FFN rows have at most 81. When
// the list is full the last slot is not closed any more: it reaches to the
// row's last live beat, and the consumer drops the dead beats inside. Slower
// for such a row, never wrong.
//
// How the scan runs (sparse), one zero-map beat a cycle:
//   cycle s      start_i: scan_beat_r = 0
//   cycle s + 1  zm_beat_o = 0 (the zero map reads beat 0)
//   cycle s + 2  zm_dead_i is beat 0's; check_beat_r = 0: update the open
//                run, write the live map, maybe close a run into the list;
//                zm_beat_o = 1 ...
//   cycle s + beats + 1  the last beat is checked
//   cycle s + beats + 2  finish: close the open run, ready_o next cycle.
//
// Only the control bits (scan state, ready) use rst_n.
module npu_fc_runs #(
  parameter SLOTS = 128   // Runs the list holds, a power of 2, <= 256.
) (
  input                      clk,
  input                      rst_n,

  input                      start_i,
  input                      sparse_i,
  input      [9:0]           beats_i,
  output                     ready_o,

  output     [8:0]           zm_beat_o,
  input                      zm_dead_i,
  input                      zm_busy_i,

  output     [$clog2(SLOTS):0] runs_o,
  output reg [8:0]           last_o,
  input      [$clog2(SLOTS)-1:0] a_run_i,
  output     [8:0]           a_first_o,
  output     [8:0]           a_last_o,
  input      [$clog2(SLOTS)-1:0] b_run_i,
  output     [8:0]           b_first_o,
  output     [8:0]           b_last_o,
  input      [8:0]           live_beat_i,
  output                     live_o
);

  localparam SW = $clog2(SLOTS);

  // ------------------------------------------------------- scan control
  reg        dense_r;      // The FC is dense: one run, every beat live.
  reg        scanning_r;   // Issuing zero-map reads.
  reg        checking_r;   // zm_dead_i is valid for check_beat_r.
  reg        finish_r;     // The cycle after the last check.
  reg        ready_r;
  reg [8:0]  scan_beat_r;
  reg [8:0]  check_beat_r;
  reg [8:0]  final_beat_r; // beats_i - 1.
  wire       scan_step = scanning_r && !zm_busy_i;  // A read this cycle.

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      scanning_r <= 1'b0;
      checking_r <= 1'b0;
      finish_r   <= 1'b0;
      ready_r    <= 1'b1;
    end else if (start_i) begin
      scanning_r <= sparse_i;
      checking_r <= 1'b0;
      finish_r   <= 1'b0;
      ready_r    <= !sparse_i;
    end else begin
      if (scan_step && scan_beat_r == final_beat_r) scanning_r <= 1'b0;
      checking_r <= scan_step;
      finish_r   <= checking_r && check_beat_r == final_beat_r;
      if (finish_r) ready_r <= 1'b1;
    end
  end

  always @(posedge clk) begin
    if (start_i) begin
      dense_r      <= !sparse_i;
      scan_beat_r  <= 9'd0;
      final_beat_r <= beats_i[8:0] - 9'd1;
    end else if (scan_step) begin
      scan_beat_r <= scan_beat_r + 9'd1;
    end
    check_beat_r <= scan_beat_r;
  end

  assign zm_beat_o = scan_beat_r;
  assign ready_o   = ready_r;

  // ------------------------------------------------------- the open run
  // One beat per checking cycle:
  //   live:          open a run at this beat if none is open; it is now the
  //                  run's last live beat; no dead beat pending.
  //   dead, pending: the second dead beat in a row closes the open run
  //                  (unless the list is down to its last slot).
  //   dead:          one dead beat pending (merged if a live one follows).
  wire       live_now = !zm_dead_i;
  reg        open_r;
  reg        pending_r;
  reg [8:0]  open_first_r;
  reg [8:0]  open_last_r;
  reg [SW:0] count_r;

  wire last_slot = count_r == SLOTS - 1;
  wire close_now = checking_r && !live_now && open_r && pending_r && !last_slot;
  wire close_end = finish_r && open_r;
  wire write_run = close_now || close_end;

  always @(posedge clk) begin
    if (start_i) begin
      open_r    <= 1'b0;
      pending_r <= 1'b0;
      count_r   <= sparse_i ? {(SW+1){1'b0}} : 1;
      last_o    <= beats_i[8:0] - 9'd1;
    end else begin
      if (checking_r) begin
        if (live_now) begin
          if (!open_r) open_first_r <= check_beat_r;
          open_r      <= 1'b1;
          open_last_r <= check_beat_r;
          pending_r   <= 1'b0;
        end else if (close_now) begin
          open_r    <= 1'b0;
          pending_r <= 1'b0;
        end else if (open_r) begin
          pending_r <= 1'b1;
        end
      end
      if (write_run) count_r <= count_r + 1'b1;
      if (finish_r) last_o <= open_last_r;
    end
  end

  assign runs_o = count_r;

  // ------------------------------------------------------- the run list
  // LUT RAM with one read-write port (address: the slot being written
  // while building, port A's run once ready) and one read port (B). A
  // dense FC writes its one run, {0, beats - 1}, in the start cycle.
  reg  [17:0]   runs [0:SLOTS-1];
  wire [SW-1:0] port_a = start_i ? {SW{1'b0}}
                       : ready_r ? a_run_i : count_r[SW-1:0];
  wire          run_we = (start_i && !sparse_i) || write_run;
  wire [17:0]   run_data = start_i ? {9'd0, beats_i[8:0] - 9'd1}
                                   : {open_first_r, open_last_r};

  always @(posedge clk) begin
    if (run_we) runs[port_a] <= run_data;
  end

  wire [17:0] run_a = runs[port_a];
  wire [17:0] run_b = runs[b_run_i];
  assign a_first_o = run_a[17:9];
  assign a_last_o  = run_a[8:0];
  assign b_first_o = run_b[17:9];
  assign b_last_o  = run_b[8:0];

  // ------------------------------------------------------- the live map
  // Written by the scan, read by the consumer once ready (one address).
  reg        live_map [0:511];
  wire [8:0] live_addr = ready_r ? live_beat_i : check_beat_r;

  always @(posedge clk) begin
    if (checking_r) live_map[live_addr] <= live_now;
  end

  assign live_o = dense_r || live_map[live_addr];

endmodule
