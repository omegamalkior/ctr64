# ctr64 - Nintendo 3DS frontend. Configured through the top-level CMakeLists with the 3ds-release preset.
enable_language(ASM CXX)

set(CMAKE_C_STANDARD 11)

# -DCTR64_RETROARCH_CORE=ON: the RetroArch 3DS core (libretro_ctr.a for RetroArch's Makefile.ctr)
# instead of the ctr64 app; everything is built with CTR64_RA (see src/ra/ra_glue.c)
option(CTR64_RETROARCH_CORE "build the RetroArch 3DS core instead of the app" OFF)
if(CTR64_RETROARCH_CORE)
  add_compile_definitions(CTR64_RA=1)
endif()

include(${CMAKE_CURRENT_SOURCE_DIR}/core.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/gliden64.cmake)

# PICA200 vertex/geometry shaders (picasso) -> one .shbin, embedded into the executable.
# DVLE[0] = basic (UI, presentation), DVLE[1] = gfx (GLideN64 backend),
# DVLE[2] = rect.v.pica, DVLE[3] = rect.g.pica (2-vtx G_TEXRECT quad expansion)
ctr_add_shader_library(ctr64_shaders shaders/basic.v.pica shaders/gfx.v.pica shaders/rect.v.pica shaders/rect.g.pica)
dkp_add_embedded_binary_library(ctr64_shaders_bin ctr64_shaders)

if(CTR64_RETROARCH_CORE)
  add_library(ctr64_ra STATIC
    src/vtrace.c
    src/ra/ra_glue.c
    src/video.c
    src/settings.c
    src/frameskip.c
    src/gfx_async.c
    src/audio_async.c
    src/rom_stream.c
    src/ctru_abi.c
    src/pica/pica.c
    src/pica/pica_state.c)
  target_include_directories(ctr64_ra PRIVATE src ${CMAKE_SOURCE_DIR}/common
    ${CMAKE_SOURCE_DIR}/third_party/mupen64plus-libretro-nx/custom
    ${CMAKE_SOURCE_DIR}/third_party/mupen64plus-libretro-nx/mupen64plus-core/subprojects/md5)
  target_compile_options(ctr64_ra PRIVATE -Wall -Wno-unused-parameter -O2)
  set_source_files_properties(src/ctru_abi.c PROPERTIES COMPILE_OPTIONS -fshort-enums)
  target_link_libraries(ctr64_ra PRIVATE ctr64_shaders_bin ctr64_core)
  # one archive for RetroArch: every object of the core, GLideN64, the glue and the shaders
  set(RA_LIB ${CMAKE_CURRENT_BINARY_DIR}/libretro_ctr.a)
  add_custom_command(OUTPUT ${RA_LIB}
    COMMAND ${CMAKE_COMMAND} -E remove -f ${RA_LIB}
    COMMAND sh -c "printf 'CREATE ${RA_LIB}\\nADDLIB $<TARGET_FILE:ctr64_core>\\nADDLIB $<TARGET_FILE:ctr64_gliden64>\\nADDLIB $<TARGET_FILE:ctr64_ra>\\nSAVE\\nEND\\n' | ${CMAKE_AR} -M"
    DEPENDS ctr64_core ctr64_gliden64 ctr64_ra
    VERBATIM)
  add_custom_target(retroarch_core ALL DEPENDS ${RA_LIB})
  return()
endif()

add_executable(ctr64
  src/main.c
  src/devfiles.c
  src/prof.c
  src/bench.c
  src/memcpy_prof.c
  src/crash.c
  src/frameskip.c
  src/gfx_async.c
  src/audio_async.c
  src/menu.c
  src/settings.c
  src/control_map.c
  src/audio_ndsp.c
  src/core_host.c
  src/ctru_abi.c
  src/gpu_test.c
  src/rom_browser.c
  src/boxart.c
  src/border.c
  src/vtrace.c
  src/vru.c
  src/vru_rec.c
  src/vru_model.S
  src/jpg.c
  src/rom_title.c
  src/rom_stream.c
  src/ui/ui.c
  src/video.c
  src/pica/pica.c
  src/pica/pica_state.c)

target_include_directories(ctr64 PRIVATE src ${CMAKE_SOURCE_DIR}/common)
# devkitPro portlibs (3ds-curl, 3ds-mbedtls, 3ds-libpng, 3ds-zlib): box art downloads, src/boxart.c
target_include_directories(ctr64 PRIVATE ${DEVKITPRO}/portlibs/3ds/include)
target_link_directories(ctr64 PRIVATE ${DEVKITPRO}/portlibs/3ds/lib)
# gfx_async.c uses the core's plugin headers (custom/ holds mupen64plus-next_common.h)
set_source_files_properties(src/gfx_async.c src/audio_async.c PROPERTIES INCLUDE_DIRECTORIES
  ${CMAKE_SOURCE_DIR}/third_party/mupen64plus-libretro-nx/custom)
# rom_stream.c computes the ROM's MD5 with the core's md5.c
set_source_files_properties(src/rom_stream.c PROPERTIES INCLUDE_DIRECTORIES
  ${CMAKE_SOURCE_DIR}/third_party/mupen64plus-libretro-nx/mupen64plus-core/subprojects/md5)
# libctru's own struct layouts (1-byte enums); see src/ctru_abi.c
set_source_files_properties(src/ctru_abi.c PROPERTIES COMPILE_OPTIONS -fshort-enums)
set_source_files_properties(src/pica/pica.c src/pica/pica_state.c src/gfx_async.c src/audio_async.c
  PROPERTIES COMPILE_OPTIONS "-O3;-ffast-math;-fomit-frame-pointer")
target_compile_options(ctr64 PRIVATE -Wall -Wextra -Wno-unused-parameter -O2 -flto=auto)
target_link_libraries(ctr64 PRIVATE ctr64_shaders_bin ctr64_gliden64 ctr64_core ctr64_gliden64 stdc++
  curl mbedtls mbedx509 mbedcrypto png z) # box art downloads (src/boxart.c): devkitPro 3ds-curl, 3ds-mbedtls
if(CTR64_PGO STREQUAL "gen") # instrumented compiler (core.cmake)
  target_link_libraries(ctr64 PRIVATE gcov)
  target_compile_definitions(ctr64 PRIVATE CTR64_PGO_GEN=1)
endif()
# The core uses int-sized enums (see core.cmake); libctru's structs shared with ctr64 code
# do not depend on enum storage size, so the mixed-enum-size link is intentional.
target_link_options(ctr64 PRIVATE -flto=auto -Wl,--no-enum-size-warning -Wl,--wrap=abort -Wl,--wrap=__system_allocateHeaps -Wl,--wrap=_sbrk_r
  -Wl,--wrap=fopen # devfiles.c: missing files in the data folder answered without the SD card
  -Wl,--wrap=exit)  # crash.c: ctr64's threads end before the process does
# development: bytes copied by memcpy per caller (src/memcpy_prof.c, sdmc:/3ds/ctr64/memcpy.log)
option(CTR64_MEMCPY_PROF "count memcpy bytes per caller" OFF)
if(CTR64_MEMCPY_PROF)
  target_compile_definitions(ctr64 PRIVATE CTR64_MEMCPY_PROF=1)
  target_link_options(ctr64 PRIVATE -Wl,--wrap=memcpy)
endif()

# development: remote test mode (src/remote.c: with remote.txt on the SD card the PC sends files,
# installs builds and starts test runs over Wi-Fi on port 5050). Never in a release build.
option(CTR64_REMOTE "remote test mode (development builds only)" OFF)
option(CTR64_STARTLOG "test build: each step of starting to sdmc:/ctr64_start.txt and the bottom screen" OFF)
if(CTR64_STARTLOG)
  target_compile_definitions(ctr64 PRIVATE CTR64_STARTLOG=1)
endif()
# Old 3DS 96 MB build (ctr64_o3ds_big.cia, handover/scripts/rsf_o3big.rsf): reboots the console
# into itself so the 96 MB memory layout applies (src/main.c o3big_*)
option(CTR64_O3DS_BIG "Old 3DS 96 MB build" OFF)
if(CTR64_O3DS_BIG)
  target_compile_definitions(ctr64 PRIVATE CTR64_O3DS_BIG=1)
endif()
# test build: an Old 3DS on a New 3DS (src/o3ds_sim.c): the app sees an Old 3DS and never turns on
# 804 MHz + L2 cache; with an rsf in the legacy memory layout (SystemModeExt: Legacy) it also
# gets the Old 3DS's 80/96 MB (tools/remote/profsweep/o3ds_sim/)
option(CTR64_SIM_O3DS "test build: behave as an Old 3DS on a New 3DS" OFF)
if(CTR64_SIM_O3DS)
  target_sources(ctr64 PRIVATE src/o3ds_sim.c)
  target_link_options(ctr64 PRIVATE -Wl,--wrap=APT_CheckNew3DS -Wl,--wrap=osSetSpeedupEnable)
  target_compile_definitions(ctr64 PRIVATE CTR64_SIM_O3DS=1)
endif()
if(CTR64_REMOTE)
  target_sources(ctr64 PRIVATE src/remote.c)
  target_sources(ctr64 PRIVATE src/gsp_diag.c)
  target_link_options(ctr64 PRIVATE -Wl,--wrap=gspSubmitGxCommand
    -Wl,--wrap=svcSendSyncRequest -Wl,--wrap=svcMapMemoryBlock)
  target_compile_definitions(ctr64 PRIVATE CTR64_REMOTE=1)
endif()

# Release version: here, in the CIA's title version (makerom -ver, scripts/build-3ds.ps1) and
# shown on the game list and in core.log.
set(CTR64_VERSION "0.9.6")
target_compile_definitions(ctr64 PRIVATE CTR64_VERSION="${CTR64_VERSION}")

ctr_generate_smdh(ctr64.smdh
  NAME "ctr64"
  DESCRIPTION "N64 emulator ${CTR64_VERSION}"
  AUTHOR "ctr64"
  ICON "${CMAKE_CURRENT_SOURCE_DIR}/cia/icon.png")  # 48x48, from tools/icon/make_final.py

ctr_create_3dsx(ctr64 SMDH ctr64.smdh)

# the VRU phoneme model (tools/vru) is .incbin-ed by src/vru_model.S
set_source_files_properties(src/vru_model.S PROPERTIES
  COMPILE_FLAGS "-I${CMAKE_CURRENT_SOURCE_DIR}/data -Wa,-I${CMAKE_CURRENT_SOURCE_DIR}/data"
  OBJECT_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/data/vru_model.bin")
