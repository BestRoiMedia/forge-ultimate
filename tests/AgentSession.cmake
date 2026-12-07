cmake_minimum_required(VERSION 3.24)
file(MAKE_DIRECTORY "${WORK}")
file(WRITE "${WORK}/good.forge" "asset block {\n b = box([1m, 1m, 1m])\n show b\n}\n")
file(WRITE "${WORK}/failing.forge" "asset block {\n b = box([1m, 1m, 1m])\n require budget(triangles) <= 1\n show b\n}\n")
file(WRITE "${WORK}/broken.forge" "asset block {\n b = )\n}\n")
file(WRITE "${WORK}/requests.jsonl" [=[
{"cmd":"hello","fields":["/product","/protocol","/commands"]}
{"cmd":"create","id":"box","dimensions":[1,1,1],"fields":["/~2"]}
{"cmd":"create","id":"box","dimensions":[1,1,1]}
{"cmd":"inspect","id":"box","request_id":3,"fields":["/triangles","/bounds_m/1/0","/missing","/bounds_m/099","/bounds_m/99999999999999999999999999999999999999"]}
{"cmd":"carve","id":"box","dimensions":[0.2,0.2,2],"center":[0,0,0]}
{"cmd":"inspect","id":"box"}
{"cmd":"cut","id":"box","outputs":["a","b"],"normal":[1,0,0]}
{"cmd":"inspect","id":"a","fields":["/volume_m3"]}
{"cmd":"export","id":"a","format":"obj","path":"cut.obj","replace":true}
{"cmd":"carve","id":"box","dimensions":[0],"center":[0,0,0],"fields":[]}
{"cmd":"inspect","id":"box"}
{"cmd":"check","recipe":"good.forge","cache_directory":"cache","out":"unexpected-export","fields":["/asset","/total_triangles"]}
{"cmd":"check","recipe":"failing.forge","cache_directory":"cache","fields":[],"request_id":"budget"}
{"cmd":"explain","recipe":"broken.forge","fields":[],"request_id":"syntax"}
{"cmd":"explain","recipe":"good.forge","fields":[]}
{"cmd":"cloth_layer","id":"patch","guide":{"version":1,"rows":[],"thickness_m":0.004}}
{"cmd":"cloth_layer","id":"patch","guide":{"version":1,"rows":[[[0,0,0],[0.1,0,0]],[[0,0.2,0.03],[0.1,0.2,0.03]]],"thickness_m":0.004}}
{"cmd":"inspect","id":"patch","fields":["/triangles","/watertight"]}
{"cmd":"quit","request_id":"end"}
]=])
execute_process(COMMAND "${FORGE}" WORKING_DIRECTORY "${WORK}"
  INPUT_FILE "${WORK}/requests.jsonl" OUTPUT_FILE "${WORK}/replies.jsonl"
  COMMAND_ERROR_IS_FATAL ANY)
file(STRINGS "${WORK}/replies.jsonl" replies)
list(LENGTH replies count)
if(NOT count EQUAL 19)
  message(FATAL_ERROR "Expected 19 JSONL replies, received ${count}")
endif()

function(value output index)
  list(GET replies ${index} reply)
  string(JSON result GET "${reply}" ${ARGN})
  set(${output} "${result}" PARENT_SCOPE)
endfunction()
function(expect index expected)
  value(actual ${index} ${ARGN})
  if(NOT actual STREQUAL expected)
    message(FATAL_ERROR "Reply ${index}, ${ARGN}: expected [${expected}], got [${actual}]")
  endif()
endfunction()

expect(0 "forge-ultimate" fields "/product")
expect(0 "forge/1" fields "/protocol")
value(commands 0 fields "/commands")
string(JSON command_count LENGTH "${commands}")
math(EXPR last "${command_count} - 1")
foreach(index RANGE 0 ${last})
  string(JSON name GET "${commands}" ${index})
  list(APPEND advertised "${name}")
endforeach()
foreach(required check explain cloth_layer cloth_cut cloth_fray motion_check retarget quit)
  if(NOT required IN_LIST advertised)
    message(FATAL_ERROR "Missing command in hello reply: ${required}")
  endif()
endforeach()
expect(1 OFF ok)
expect(2 ON ok)
value(triangles 2 triangles)
expect(3 "${triangles}" fields "/triangles")
expect(3 "0.5" fields "/bounds_m/1/0")
expect(3 3 request_id)
value(selected 3 fields)
string(JSON size LENGTH "${selected}")
if(NOT size EQUAL 2)
  message(FATAL_ERROR "Unmatched field selectors should be omitted")
endif()
value(carved 4 volume_m3)
value(original 2 volume_m3)
if(NOT carved LESS original)
  message(FATAL_ERROR "Expected carve to reduce volume")
endif()
expect(5 "${carved}" volume_m3)
expect(6 ON volume_conserved)
value(half 6 outputs metrics volume_m3)
expect(7 "${half}" fields "/volume_m3")
expect(8 "${half}" metrics volume_m3)
expect(9 OFF ok)
expect(10 "${carved}" volume_m3)
expect(11 "block" fields "/asset")
if(EXISTS "${WORK}/unexpected-export")
  message(FATAL_ERROR "check exported artifacts")
endif()
expect(12 OFF ok)
expect(12 "budget" request_id)
expect(12 OFF assertions 0 pass)
expect(13 OFF ok)
expect(13 "syntax" request_id)
expect(13 2 line)
value(column 13 column)
if(column LESS 1)
  message(FATAL_ERROR "Missing source column")
endif()
expect(14 "{}" fields)
expect(15 OFF ok)
expect(16 ON watertight)
expect(16 "patch" id)
value(layer_triangles 16 triangles)
expect(17 "${layer_triangles}" fields "/triangles")
expect(17 ON fields "/watertight")
expect(18 "end" request_id)

# A single recipe must produce the same contact cues and samples through either entry point.
