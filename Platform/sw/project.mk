# Software build settings for the final project (BERT-Medium on TFLM).
#
# Setting MODEL_FILE and MODEL_PROFILE embeds the model and adds the `t` entry
# to the main menu. Every other knob keeps the default from sw/Makefile.

MODEL_FILE := bert_medium_int8.tflite

# The Makefile compiles models/$(MODEL_PROFILE)_profile.cc, so this is the file
# name prefix. The name the firmware prints ("bert_medium_classifier") is a
# string inside that file.
MODEL_PROFILE := bert_stream_fe

# Bytes, pasted into -DTENSOR_ARENA_SIZE. The spec's sample output shows
# "Tensor arena: 8000000 bytes".
TENSOR_ARENA_SIZE := 8000000
