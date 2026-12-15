`timescale 1ns / 1ps

// Tag and valid bits for one D-cache way. The CPU lookup is asynchronous
// on its own set index. The other port reads the current maintenance set
// and writes on the rising edge (refill, flush or invalidate).
module tag_block18b(
    input clk,
    input [8:0] index,
    input write,
    input [17:0] tag_i,
    output [17:0] tag_o,
    input wr_vld,
    input vld_i,
    output vld_o,
    input [8:0] lookup_index,
    output [17:0] lookup_tag,
    output lookup_vld
);
    (* ram_style = "distributed" *) reg [17:0] tags [0:511];
    (* ram_style = "distributed" *) reg valid [0:511];

    integer i;
    initial begin
        for (i = 0; i < 512; i = i + 1) begin
            tags[i] = 0;
            valid[i] = 0;
        end
    end

    always @(posedge clk) begin
        if (write) tags[index] <= tag_i;
        if (wr_vld) valid[index] <= vld_i;
    end

    assign tag_o = tags[index];
    assign vld_o = valid[index];
    assign lookup_tag = tags[lookup_index];
    assign lookup_vld = valid[lookup_index];
endmodule
