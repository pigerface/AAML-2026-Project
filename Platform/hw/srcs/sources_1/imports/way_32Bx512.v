`timescale 1ns / 1ps

// One 512-set D-cache way, with a 32-byte data line per set. The CPU
// looks up tag and valid at lookup_index independently of line operations
// on index (data, dirty bit, refill and fence walk).
module way_32Bx512(
    input clk,
    input cpu_wr,
    input mem_wr,
	input wr_vld,
	input wr_dty,
    input [3:0]mask, //
    input [17:0]tag_i,
    input [8:0]index,
    input [8:0] lookup_index,
    input [2:0]word_offset, // equal to the first three of 5 bits offset.
    input [31:0]cpu_data_i,
    input [255:0]mem_data_i,
	input vld_i,
	input dty_i,
    
    output [31:0]cpu_data_o,
    output [255:0]mem_data_o,
    output vld_o,
    output dty_o,
    output [17:0]tag_o,
    output lookup_vld,
    output [17:0] lookup_tag
);
    tag_block18b t_arr (
        .clk(clk),
        .index(index),
        .write(mem_wr),
        .tag_i(tag_i),
        .tag_o(tag_o),
        .wr_vld(wr_vld),
        .vld_i(vld_i),
        .vld_o(vld_o),
        .lookup_index(lookup_index),
        .lookup_tag(lookup_tag),
        .lookup_vld(lookup_vld)
    );

    DistributedRAM #(
        .DATA_WIDTH(1),
        .ADDR_WIDTH(9)
    ) dty_arr (
        .a(index),
        .d(dty_i),
        .clk(clk),
        .we(wr_dty),
        .spo(dty_o)
    );
    
    data_block32B d_arr (
        .clk(clk),
        .cpu_wr(cpu_wr),
        .mem_wr(mem_wr),
        .mask(mask),
        .index(index),
        .word_offset(word_offset),
        .cpu_data_i(cpu_data_i),
        .mem_data_i(mem_data_i),
        .cpu_data_o(cpu_data_o),
        .mem_data_o(mem_data_o)
    );
endmodule
