module Register #(parameter sp_init = 65536) (
    input clk,
    input rst_n,

    input [4:0] rs1,
    input [4:0] rs2,
    
    input wr_en,
    input [4:0] rd,
    input [31:0] data_i,
    
    output [31:0] rd_data1_o,
    output [31:0] rd_data2_o
);
    reg [31:0] regs [0:31];

    // Timing fix: written on posedge instead of negedge. The bypass gives
    // the same write-through the negedge write gave: a reader in ID sees the
    // value WB is writing in this same cycle. Removes the half-cycle paths
    // (WB -> regs, regs -> EX, reset recovery on regs).
    wire wr_hit1 = wr_en && (rd != 5'd0) && (rd == rs1);
    wire wr_hit2 = wr_en && (rd != 5'd0) && (rd == rs2);
    assign rd_data1_o = wr_hit1 ? data_i : regs[rs1];
    assign rd_data2_o = wr_hit2 ? data_i : regs[rs2];

    always @(posedge clk, negedge rst_n) begin
        if(~rst_n) begin
            regs[0] <= 0; regs[1] <= 0; regs[2] <= sp_init; regs[3] <= 0;
            regs[4] <= 0; regs[5] <= 0; regs[6] <= 0; regs[7] <= 0;
            regs[8] <= 0; regs[9] <= 0; regs[10] <= 0; regs[11] <= 0;
            regs[12] <= 0; regs[13] <= 0; regs[14] <= 0; regs[15] <= 0;
            regs[16] <= 0; regs[17] <= 0; regs[18] <= 0; regs[19] <= 0;
            regs[20] <= 0; regs[21] <= 0; regs[22] <= 0; regs[23] <= 0;
            regs[24] <= 0; regs[25] <= 0; regs[26] <= 0; regs[27] <= 0;
            regs[28] <= 0; regs[29] <= 0; regs[30] <= 0; regs[31] <= 0;
        end
        else if(wr_en)
            regs[rd] <= (rd == 0) ? 0 : data_i;
    end

endmodule
