# Embed a PTX file as a C array: -DPTX=<file(s)> -DOUT=<cpp>
list(FILTER PTX INCLUDE REGEX "\\.ptx$")
list(GET PTX 0 PTX_FILE)
file(READ "${PTX_FILE}" hex HEX)
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," arr "${hex}")
file(WRITE "${OUT}" "// generated from ${PTX_FILE}\nextern \"C\" const char forge_pathtrace_optix_ptx[] = {${arr}0x00};\nextern \"C\" const unsigned long long forge_pathtrace_optix_ptx_size = sizeof(forge_pathtrace_optix_ptx) - 1;\n")
