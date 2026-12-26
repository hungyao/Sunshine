# ptx_to_c.cmake - Convert a PTX text file to a null-terminated C char array initializer.
# Input:  PTX_FILE  - path to .ptx file
# Output: OUT_FILE  - path to write C initializer (e.g. {0x2f,0x2f,...,0x00})

file(READ "${PTX_FILE}" _hex HEX)
string(LENGTH "${_hex}" _hex_len)
math(EXPR _num_bytes "${_hex_len} / 2")

# Replace each pair of hex digits with "0xXX,"
string(REGEX REPLACE "([0-9a-fA-F][0-9a-fA-F])" "0x\\1," _bytes "${_hex}")
# Break lines every 16 bytes (80 chars) for readability
string(REGEX REPLACE "((0x[0-9a-fA-F][0-9a-fA-F],){16})" "\\1\n" _bytes "${_bytes}")

file(WRITE "${OUT_FILE}" "{\n${_bytes}0x00\n}\n")
