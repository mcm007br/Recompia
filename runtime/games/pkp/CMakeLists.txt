# SPDX-License-Identifier: GPL-3.0-or-later
# The game module (docs/GAME_BOUNDARY.md, pkp_game.h). Libraries, each a superset of the one before:
#   nxrt_game_pkp_data   identity, branding, factory controls.ini, the [pkp] key table (pure data)
#   nxrt_game_pkp_core   + title facts, test probes (links nxrt)
#   nxrt_game_pkp        + play-mode hooks (links nxrt_gfx; only with NXRT_BUILD_GFX). pkp.exe links this one.
set(_pkp "${CMAKE_CURRENT_SOURCE_DIR}")
set(_rt "${PROJECT_SOURCE_DIR}")
# Which build of the game's main this game layer is for (core/pkp_game_version.h): 300 = 3.0.0 (the source's own values), 201 = 2.0.1a
# (every M()/A() goes through the generated core/pkp_layout_v201.inc; a value with no 2.0.1a counterpart does not compile).
set(PKP_GAME_BUILD "300" CACHE STRING "game main build: 300 (3.0.0) or 201 (2.0.1a)")
set_property(CACHE PKP_GAME_BUILD PROPERTY STRINGS 300 201)
if(NOT PKP_GAME_BUILD MATCHES "^(300|201)$")
    message(FATAL_ERROR "PKP_GAME_BUILD must be 300 or 201, not '${PKP_GAME_BUILD}'")
endif()
add_compile_definitions(PKP_GAME_BUILD=${PKP_GAME_BUILD})
# The hook sites the lift was made from, as a short hash (line endings folded) in the co-op rules (pkp_coop.h kCoopRules): a build lifted
# from other sites is refused at the co-op join. Read at configure time only: main.sites is not made a configure dependency, because
# NxRecomp.cmake already declares it in builds that move the guest layout (Android), and ninja refuses one file declared twice under
# two spellings (a stale lift is caught by pkp_lift_check).
if(PKP_GAME_BUILD STREQUAL "201")   # the site list of the build this game layer is for (recomp/games/pkp/config.py for_build)
    set(_pkp_sites "${_rt}/../recomp/games/pkp/main201.sites")
else()
    set(_pkp_sites "${_rt}/../recomp/games/pkp/main.sites")
endif()
if(EXISTS "${_pkp_sites}")
    file(READ "${_pkp_sites}" _pkp_sites_text)
    string(REPLACE "\r\n" "\n" _pkp_sites_text "${_pkp_sites_text}")
    string(SHA256 _pkp_sites_hash "${_pkp_sites_text}")
    string(SUBSTRING "${_pkp_sites_hash}" 0 12 _pkp_sites_hash)
else()
    set(_pkp_sites_hash "nosites")
endif()
message(STATUS "pkp: main.sites hash ${_pkp_sites_hash}")
add_compile_definitions(PKP_SITES_HASH="${_pkp_sites_hash}")
# The sites of the same file, one per line, for the world programs' start-up hook census (core/pkp_hook_census.cpp).
# Written only when it changes, so an unchanged list recompiles nothing.
set(_pkp_hook_sites "")
if(EXISTS "${_pkp_sites}")
    foreach(_kind "entryhook=Entry" "midhook=Mid" "inline=Inline")
        string(REGEX REPLACE "=.*" "" _word "${_kind}")
        string(REGEX REPLACE ".*=" "" _name "${_kind}")
        string(REGEX MATCHALL "(^|\n)[ \t]*${_word}[ \t]+0x[0-9a-fA-F]+" _pkp_site_lines "${_pkp_sites_text}")
        foreach(_line IN LISTS _pkp_site_lines)
            string(REGEX MATCH "0x[0-9a-fA-F]+" _addr "${_line}")
            string(APPEND _pkp_hook_sites "{HookKind::${_name}, ${_addr}ull},\n")
        endforeach()
    endforeach()
endif()
set(_pkp_gen "${CMAKE_CURRENT_BINARY_DIR}/generated")
set(_pkp_hook_sites_inc "${_pkp_gen}/pkp_hook_sites.inc")
set(_pkp_hook_sites_old "")
if(EXISTS "${_pkp_hook_sites_inc}")
    file(READ "${_pkp_hook_sites_inc}" _pkp_hook_sites_old)
endif()
if(NOT _pkp_hook_sites_old STREQUAL _pkp_hook_sites)
    file(WRITE "${_pkp_hook_sites_inc}" "${_pkp_hook_sites}")
endif()
# Cross-platform game-layer source hash (H7): SHA-256 over runtime/games/pkp/**/*.{h,cpp,inc} with CRLF folded to LF,
# so Windows and Linux builds from the same commit agree on Hello::runtime_build without including runtime/src/.
file(GLOB_RECURSE _pkp_world_srcs LIST_DIRECTORIES false RELATIVE "${_pkp}" CONFIGURE_DEPENDS
    "${_pkp}/*.h" "${_pkp}/*.cpp" "${_pkp}/*.inc")
list(SORT _pkp_world_srcs)
set(_pkp_src_manifest "")
set(_pkp_world_srcs_abs "")
foreach(_rel IN LISTS _pkp_world_srcs)
    set(_abs "${_pkp}/${_rel}")
    list(APPEND _pkp_world_srcs_abs "${_abs}")
    file(READ "${_abs}" _txt)
    string(REPLACE "\r\n" "\n" _txt "${_txt}")
    string(SHA256 _fh "${_txt}")
    string(APPEND _pkp_src_manifest "${_rel}:${_fh}\n")
endforeach()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_pkp_world_srcs_abs})
string(SHA256 _pkp_world_src_hash "${_pkp_src_manifest}")
string(SUBSTRING "${_pkp_world_src_hash}" 0 12 _pkp_world_src_hash)
message(STATUS "pkp: world source hash ${_pkp_world_src_hash}")
add_compile_definitions(PKP_WORLD_SOURCE_HASH="${_pkp_world_src_hash}")
set(NXRT_GAME_PKP_INCLUDES "${_rt}/include" "${_rt}/games" "${_pkp}" "${_rt}/src/gfx" "${_rt}/src/gfx/play")
if(NXRT_TESTTOOLS OR NXRT_TEST_SCRIPTS)
    list(APPEND NXRT_GAME_PKP_INCLUDES "${_rt}/src/testtools")   # test/pkp_tt_probe.cpp
endif()

add_library(nxrt_game_pkp_data STATIC
    "${_pkp}/core/pkp_data.cpp"
    "${_pkp}/core/pkp_settings_table.cpp")
target_include_directories(nxrt_game_pkp_data PUBLIC ${NXRT_GAME_PKP_INCLUDES})
# release builds: every gameplay mod switch of the [pkp] table defaults on unless opt_in, or the table does not compile (pkp_settings_table.cpp)
option(PKP_GAMEPLAY_DEFAULTS_CHECK "refuse a [pkp] gameplay mod that defaults off (game-build sets it with PKP_RELEASE)" OFF)
target_compile_definitions(nxrt_game_pkp_data PRIVATE PKP_GAMEPLAY_DEFAULTS_CHECK=$<BOOL:${PKP_GAMEPLAY_DEFAULTS_CHECK}>)
target_compile_features(nxrt_game_pkp_data PUBLIC cxx_std_20)

add_library(nxrt_game_pkp_core STATIC "${_pkp}/core/pkp_core.cpp")
if(NXRT_TESTTOOLS OR NXRT_TEST_SCRIPTS)
    # the test tooling's read-only state probes (registered in pkp_core.cpp); release packages build them for scripted runs (the
    # optimized build's play-test waits until the player is in the world and outdoors)
    target_sources(nxrt_game_pkp_core PRIVATE "${_pkp}/test/pkp_tt_probe.cpp")
endif()
target_link_libraries(nxrt_game_pkp_core PUBLIC nxrt_game_pkp_data nxrt)

if(TARGET nxrt_gfx)
    add_library(nxrt_game_pkp STATIC
        # core
        "${_pkp}/core/pkp_journal.cpp"
        "${_pkp}/core/pkp_journal_feature.cpp"
        "${_pkp}/core/pkp_journal_actor.cpp"
        "${_pkp}/core/pkp_journal_events.cpp"
        "${_pkp}/core/pkp_journal_talk.cpp"
        "${_pkp}/core/pkp_journal_roles.cpp"
        "${_pkp}/core/pkp_journal_player.cpp"
        "${_pkp}/core/pkp_journal_quests.cpp"
        "${_pkp}/core/pkp_journal_items.cpp"
        "${_pkp}/core/pkp_journal_travel.cpp"
        "${_pkp}/core/pkp_journal_rooms.cpp"
        "${_pkp}/core/pkp_journal_interact.cpp"
        "${_pkp}/core/pkp_journal_services.cpp"
        "${_pkp}/core/pkp_journal_services_queue.cpp"
        "${_pkp}/core/pkp_journal_services_work.cpp"
        "${_pkp}/core/pkp_journal_services_requests.cpp"
        "${_pkp}/core/pkp_journal_services_shop.cpp"
        "${_pkp}/core/pkp_journal_services_discovery.cpp"
        "${_pkp}/core/pkp_dev_teleport.cpp"
        "${_pkp}/core/pkp_game.cpp"
        "${_pkp}/core/pkp_link_digspots.cpp"
        "${_pkp}/core/pkp_link_trips.cpp"
        "${_pkp}/core/pkp_linkplay.cpp"
        "${_pkp}/core/pkp_mods.cpp"
        "${_pkp}/core/pkp_play_time.cpp"
        "${_pkp}/core/pkp_resident_census.cpp"
        "${_pkp}/core/pkp_save_files.cpp"
        "${_pkp}/core/pkp_save_uuid.cpp"
        "${_pkp}/core/pkp_settings.cpp"
        "${_pkp}/core/pkp_view_offset.cpp"
        # render
        "${_pkp}/render/pkp_render_size.cpp"
        "${_pkp}/render/pkp_dynres.cpp"
        "${_pkp}/render/pkp_render_targets.cpp"
        "${_pkp}/render/pkp_aspect.cpp"
        "${_pkp}/render/pkp_loading_backdrop.cpp"
        "${_pkp}/render/pkp_wide_text.cpp"
        "${_pkp}/render/pkp_frame_rate.cpp"
        "${_pkp}/render/pkp_gfx_heap.cpp"
        "${_pkp}/render/pkp_effect_targets.cpp"
        "${_pkp}/core/pkp_job_pool.cpp"
        "${_pkp}/core/pkp_audio_dsp.cpp"
        "${_pkp}/core/pkp_audio_dsp_filters.cpp"
        "${_pkp}/core/pkp_audio_dsp_reverb.cpp"
        "${_pkp}/core/pkp_job_spin.cpp"
        "${_pkp}/core/pkp_worker_inputs.cpp"
        "${_pkp}/core/pkp_load_failures.cpp"
        "${_pkp}/render/pkp_quality.cpp"
        "${_pkp}/render/pkp_taa.cpp"
        "${_pkp}/render/pkp_shoulder_camera.cpp"
        "${_pkp}/render/pkp_view_projection.cpp"
        # input
        "${_pkp}/input/pkp_play.cpp"
        "${_pkp}/input/pkp_mouse_camera.cpp"
        "${_pkp}/input/pkp_photo_camera.cpp"
        "${_pkp}/input/pkp_mouse_mode.cpp"
        "${_pkp}/input/pkp_aim.cpp"
        "${_pkp}/input/pkp_aim_debug.cpp"
        "${_pkp}/input/pkp_touch.cpp"
        "${_pkp}/input/pkp_touch_controls.cpp"
        "${_pkp}/input/pkp_touch_icons.cpp"
        "${_pkp}/input/pkp_touch_mode.cpp"
        "${_pkp}/input/pkp_touch_move.cpp"
        "${_pkp}/input/pkp_touch_move_change.cpp"
        "${_pkp}/input/pkp_touch_photo.cpp"
        "${_pkp}/input/pkp_touch_pinch.cpp"
        "${_pkp}/input/pkp_touch_visibility.cpp"
        "${_pkp}/input/pkp_touch_world.cpp"
        "${_pkp}/input/pkp_jump.cpp"
        "${_pkp}/input/pkp_kbm.cpp"
        "${_pkp}/input/pkp_prompt_icons.cpp"
        "${_pkp}/input/pkp_baked_prompts.cpp"
        # ui
        "${_pkp}/ui/pkp_menu.cpp"
        "${_pkp}/ui/pkp_menu_scan.cpp"
        "${_pkp}/ui/pkp_menu_draw.cpp"
        "${_pkp}/ui/pkp_menu_pick.cpp"
        "${_pkp}/ui/pkp_menu_in_game.cpp"
        "${_pkp}/ui/pkp_options.cpp"
        "${_pkp}/ui/pkp_options_model.cpp"
        "${_pkp}/ui/pkp_options_capture.cpp"
        "${_pkp}/ui/pkp_options_mods.cpp"
        "${_pkp}/ui/pkp_options_rows.cpp"
        "${_pkp}/ui/pkp_options_time.cpp"
        "${_pkp}/ui/pkp_options_items.cpp"
        "${_pkp}/ui/pkp_options_online.cpp"
        "${_pkp}/ui/pkp_options_players.cpp"
        "${_pkp}/ui/pkp_player_session.cpp"
        "${_pkp}/ui/pkp_options_icons.cpp"
        "${_pkp}/ui/pkp_options_ids.cpp"
        "${_pkp}/ui/pkp_key_guide.cpp"
        "${_pkp}/ui/pkp_cross_guide.cpp"
        "${_pkp}/ui/pkp_prompt_scale.cpp"
        "${_pkp}/ui/pkp_title.cpp"
        "${_pkp}/ui/pkp_sort.cpp"
        "${_pkp}/ui/pkp_box_tabs.cpp"
        "${_pkp}/ui/pkp_box_tabs_carry.cpp"
        "${_pkp}/ui/pkp_box_tabs_move.cpp"
        "${_pkp}/ui/pkp_box_tabs_sort.cpp"
        "${_pkp}/ui/pkp_box_tabs_storage.cpp"
        "${_pkp}/ui/pkp_box_tabs_store.cpp"
        "${_pkp}/ui/pkp_craft.cpp"
        "${_pkp}/ui/pkp_save_now.cpp"
        "${_pkp}/ui/pkp_screens.cpp"
        "${_pkp}/ui/pkp_select.cpp"
        "${_pkp}/ui/pkp_menu_touch.cpp"
        "${_pkp}/ui/pkp_menu_walk.cpp"
        "${_pkp}/ui/pkp_touch_drag.cpp"
        "${_pkp}/ui/pkp_menu_scroll.cpp"
        "${_pkp}/ui/pkp_wheel_touch.cpp"
        "${_pkp}/ui/pkp_touch_feedback.cpp"
        "${_pkp}/ui/pkp_touch_guide.cpp"
        "${_pkp}/ui/pkp_touch_map.cpp"
        "${_pkp}/ui/pkp_touch_map_entries.cpp"
        "${_pkp}/ui/pkp_touch_map_prompts.cpp"
        "${_pkp}/ui/pkp_item_edit.cpp"
        "${_pkp}/ui/pkp_time.cpp")
    if(NXRT_TESTTOOLS)
        target_sources(nxrt_game_pkp PRIVATE
            "${_pkp}/test/pkp_movie_test.cpp"
            "${_pkp}/test/pkp_taa_probe.cpp"
            "${_pkp}/test/pkp_test_bridge.cpp"
            "${_pkp}/test/pkp_test_bridge_probes.cpp"
            "${_pkp}/test/pkp_touch_probe.cpp"
            "${_pkp}/test/pkp_ws_probe.cpp"
            "${_pkp}/test/pkp_ws_world_probe.cpp"
            "${_pkp}/test/pkp_ws_live_probe.cpp"
            "${_pkp}/test/pkp_ws_move_probe.cpp"
            "${_pkp}/test/pkp_ws_talk_probe.cpp"
            "${_pkp}/test/pkp_ws_motion_probe.cpp"
            "${_pkp}/test/pkp_ws_batch_probe.cpp"
            "${_pkp}/world/shared/pkp_world_players.cpp"
            "${_pkp}/world/shared/pkp_world_residents.cpp"
            "${_pkp}/world/shared/pkp_world_trip.cpp"
            "${_pkp}/world/shared/pkp_world_dream.cpp")   # test-only features (pkp_game.cpp, NXRT_TESTTOOLS)
        target_include_directories(nxrt_game_pkp PRIVATE "${_rt}/src/net")   # win_sock.h for test/pkp_test_bridge.cpp
    endif()
    target_link_libraries(nxrt_game_pkp PUBLIC nxrt_game_pkp_core nxrt_gfx PRIVATE nxrt_miniz)
    target_sources(nxrt_game_pkp PRIVATE "${_pkp}/render/pkp_render_info.cpp")   # game::Info::render (nxrt/game_render.h)
    target_sources(nxrt_game_pkp PRIVATE "${_pkp}/core/pkp_strings.cpp")   # our own strings in the game's language (pkp_strings.h)

    # ---- Clean-room world programs (server + terminal client) ----
    # Shared proto + world/shared helpers used by both recompia-server and recompia-world.
    add_library(nxrt_game_pkp_world_common STATIC
        "${_pkp}/core/pkp_save_files.cpp"
        "${_pkp}/core/pkp_save_uuid.cpp"
        "${_pkp}/core/pkp_settings.cpp"
        "${_pkp}/core/pkp_strings.cpp"
        "${_pkp}/core/pkp_job_spin.cpp"
        "${_pkp}/core/pkp_hook_census.cpp"
        "${_pkp}/core/pkp_port.cpp"
        "${_pkp}/world/proto/pkp_world_proto_kinds.cpp"
        "${_pkp}/world/proto/pkp_world_proto_handshake.cpp"
        "${_pkp}/world/proto/pkp_world_proto_local.cpp"
        "${_pkp}/world/proto/pkp_world_proto_snapshot.cpp"
        "${_pkp}/world/proto/pkp_world_proto_entities.cpp"
        "${_pkp}/world/proto/pkp_world_proto_world.cpp"
        "${_pkp}/world/proto/pkp_world_proto_talk.cpp"
        "${_pkp}/world/proto/pkp_world_proto_game.cpp"
        "${_pkp}/world/proto/pkp_world_proto_travel.cpp"
        "${_pkp}/world/proto/pkp_world_proto_photo.cpp"
        "${_pkp}/world/proto/pkp_world_proto_moment.cpp"
        "${_pkp}/world/proto/pkp_world_proto_logs.cpp"
        "${_pkp}/world/proto/pkp_world_proto_terminal.cpp"
        "${_pkp}/world/proto/pkp_world_proto_tunnel.cpp"
        "${_pkp}/world/proto/pkp_world_proto_character.cpp"
        "${_pkp}/world/proto/pkp_world_proto_event.cpp"
        "${_pkp}/world/proto/pkp_world_proto_roster.cpp"
        "${_pkp}/world/proto/pkp_world_proto_check.cpp"
        "${_pkp}/world/shared/pkp_world_bag.cpp"
        "${_pkp}/world/shared/pkp_world_v2_bag.cpp"
        "${_pkp}/world/shared/pkp_world_list_marks.cpp"
        "${_pkp}/world/shared/pkp_world_net_codec.cpp"
        "${_pkp}/world/shared/pkp_world_msg_policy.cpp"
        "${_pkp}/world/shared/pkp_world_msg_refusal.cpp"
        "${_pkp}/world/shared/pkp_world_ledger.cpp"
        "${_pkp}/world/shared/pkp_world_state_units.cpp"
        "${_pkp}/world/shared/pkp_world_log_files.cpp"
        "${_pkp}/world/shared/pkp_world_trace.cpp"
        "${_pkp}/world/shared/pkp_world_container.cpp"
        "${_pkp}/world/shared/pkp_world_cells.cpp"
        "${_pkp}/world/shared/pkp_world_covers.cpp"
        "${_pkp}/world/shared/pkp_world_drops.cpp"
        "${_pkp}/world/shared/pkp_world_game_event.cpp"
        "${_pkp}/world/shared/pkp_world_habitats.cpp"
        "${_pkp}/world/shared/pkp_world_items.cpp"
        "${_pkp}/world/shared/pkp_world_item_out.cpp"
        "${_pkp}/world/shared/pkp_world_party.cpp"
        "${_pkp}/world/shared/pkp_world_placing.cpp"
        "${_pkp}/world/shared/pkp_world_shelves.cpp"
        "${_pkp}/world/shared/pkp_world_players.cpp"
        "${_pkp}/world/shared/pkp_world_residents.cpp"
        "${_pkp}/world/shared/pkp_world_anim.cpp"
        "${_pkp}/world/shared/pkp_world_befriended.cpp"
        "${_pkp}/world/shared/pkp_world_creature_store.cpp"
        "${_pkp}/world/shared/pkp_world_stands.cpp"
        "${_pkp}/world/shared/pkp_world_title.cpp"
        "${_pkp}/world/shared/pkp_world_trip.cpp"
        "${_pkp}/world/shared/pkp_world_domains.cpp"
        "${_pkp}/world/shared/pkp_world_dream.cpp")
    target_link_libraries(nxrt_game_pkp_world_common PUBLIC nxrt_game_pkp_core nxrt_gfx PRIVATE nxrt_miniz)
    target_include_directories(nxrt_game_pkp_world_common PRIVATE "${_pkp_gen}")   # pkp_hook_sites.inc

    # Dedicated world server game layer (recompia-server): world/server/* only, zero solo or client code.
    add_library(nxrt_game_pkp_server STATIC
        "${_pkp}/world/server/program/pkp_server_game.cpp"
        "${_pkp}/world/server/program/pkp_server_feature.cpp"
        "${_pkp}/world/server/pkp_world_domain_writers.cpp"
        "${_pkp}/world/server/pkp_world_weather.cpp"
        "${_pkp}/world/server/pkp_world_abilities.cpp"
        "${_pkp}/world/server/pkp_world_server.cpp"
        "${_pkp}/world/server/pkp_world_travel.cpp"
        "${_pkp}/world/server/pkp_world_tunnel.cpp"
        "${_pkp}/world/server/pkp_world_tunnel_admission.cpp"
        "${_pkp}/world/server/pkp_world_tunnel_session.cpp"
        "${_pkp}/world/server/pkp_world_arrival.cpp"
        "${_pkp}/world/server/pkp_world_habitat_sync.cpp"
        "${_pkp}/world/server/pkp_world_items_sync.cpp"
        "${_pkp}/world/server/pkp_world_item_records.cpp"
        "${_pkp}/world/server/pkp_world_reservations.cpp"
        "${_pkp}/world/server/pkp_world_strength.cpp"
        "${_pkp}/world/server/pkp_world_backups.cpp"
        "${_pkp}/world/server/pkp_world_import.cpp"
        "${_pkp}/world/server/pkp_world_carry.cpp"
        "${_pkp}/world/server/pkp_world_server_config.cpp"
        "${_pkp}/world/server/pkp_world_game_version.cpp"
        "${_pkp}/world/server/pkp_world_console.cpp"
        "${_pkp}/world/server/pkp_world_snapshot.cpp"
        "${_pkp}/world/server/pkp_world_bodies.cpp"
        "${_pkp}/world/server/pkp_world_tick.cpp"
        "${_pkp}/world/server/pkp_world_pause.cpp"
        "${_pkp}/world/server/pkp_world_mode_stack.cpp"
        "${_pkp}/world/server/pkp_world_entities.cpp"
        "${_pkp}/world/server/pkp_world_records.cpp"
        "${_pkp}/world/server/pkp_world_actions.cpp"
        "${_pkp}/world/server/pkp_world_challenge_players.cpp"
        "${_pkp}/world/server/pkp_world_menu_ops.cpp"
        "${_pkp}/world/server/pkp_world_tree_hits.cpp"
        "${_pkp}/world/server/pkp_world_story_notices.cpp"
        "${_pkp}/world/server/pkp_world_daily_finds.cpp"
        "${_pkp}/world/server/pkp_world_executor.cpp"
        "${_pkp}/world/server/pkp_world_inhale_trace.cpp"
        "${_pkp}/world/server/pkp_world_ability_credit.cpp"
        "${_pkp}/world/server/pkp_world_photo_count.cpp"
        "${_pkp}/world/server/pkp_world_selection_log.cpp"
        "${_pkp}/world/server/pkp_world_acting.cpp"
        "${_pkp}/world/server/pkp_world_dirty.cpp"
        "${_pkp}/world/server/pkp_world_server_character.cpp"
        "${_pkp}/world/server/pkp_world_server_deltas.cpp"
        "${_pkp}/world/server/pkp_world_follower_carry.cpp"
        "${_pkp}/world/server/pkp_world_story_followers.cpp"
        "${_pkp}/world/server/pkp_world_server_travel.cpp"
        "${_pkp}/world/server/pkp_world_server_roster.cpp"
        "${_pkp}/world/server/pkp_world_regions.cpp"
        "${_pkp}/world/server/pkp_world_state_check.cpp"
        "${_pkp}/world/server/pkp_world_player_data.cpp"
        "${_pkp}/world/server/pkp_world_friends.cpp"
        "${_pkp}/world/server/pkp_world_requests.cpp"
        "${_pkp}/world/server/pkp_world_shared_bags.cpp"
        "${_pkp}/world/server/pkp_world_item_search.cpp"
        "${_pkp}/world/server/pkp_world_pc_lesson.cpp"
        "${_pkp}/world/server/pkp_world_story_drop.cpp"
        "${_pkp}/world/server/pkp_world_story_gate.cpp"
        "${_pkp}/world/server/pkp_world_story_hints.cpp"
        "${_pkp}/world/server/pkp_world_story_moves.cpp"
        "${_pkp}/world/server/pkp_world_story_items.cpp"
        "${_pkp}/world/server/pkp_world_story_players.cpp"
        "${_pkp}/world/server/pkp_world_request_watch.cpp"
        "${_pkp}/world/server/pkp_world_building.cpp"
        "${_pkp}/world/server/pkp_world_followers.cpp"
        "${_pkp}/world/server/pkp_world_party_sync.cpp"
        "${_pkp}/world/server/pkp_world_stand_sync.cpp"
        "${_pkp}/world/server/pkp_world_passcode.cpp"
        "${_pkp}/world/server/pkp_world_event_watch.cpp"
        "${_pkp}/world/server/pkp_world_moments.cpp"
        "${_pkp}/world/server/pkp_world_scene_limits.cpp"
        "${_pkp}/world/server/pkp_world_part_source.cpp"
        "${_pkp}/world/server/pkp_world_talks.cpp"
        "${_pkp}/world/server/pkp_world_talk_commands.cpp"
        "${_pkp}/world/server/pkp_world_talk_hand.cpp"
        "${_pkp}/world/server/pkp_world_talk_photo.cpp"
        "${_pkp}/world/server/pkp_world_talk_screen.cpp"
        "${_pkp}/world/server/pkp_world_talk_storage.cpp"
        "${_pkp}/world/server/pkp_world_talk_text.cpp"
        "${_pkp}/world/server/pkp_world_talk_window.cpp"
        "${_pkp}/world/server/pkp_world_logs.cpp")
    target_link_libraries(nxrt_game_pkp_server PUBLIC nxrt_game_pkp_world_common PRIVATE nxrt_miniz)
    if(NXRT_TESTTOOLS)
        target_sources(nxrt_game_pkp_server PRIVATE
            "${_pkp}/test/pkp_test_bridge.cpp"
            "${_pkp}/test/pkp_test_bridge_probes.cpp"
            "${_pkp}/ui/pkp_screens.cpp")
        target_include_directories(nxrt_game_pkp_server PRIVATE "${_rt}/src/net")
    endif()

    # Clean-room terminal client game layer (recompia-world): port display/input, own-character gameplay mods, world/terminal/* and kept display/apply modules ONLY.
    # NEVER links legacy world/client/ cuts, drift, digest repair, outcomes, craft, glows, follow_call, logic_off, leave, or talk_ui.
    add_library(nxrt_game_pkp_terminal STATIC
        "${_pkp}/world/terminal/pkp_terminal_game.cpp"
        "${_pkp}/world/terminal/pkp_terminal_feature.cpp"
        "${_pkp}/world/terminal/pkp_terminal_client.cpp"
        "${_pkp}/world/terminal/pkp_terminal_follow.cpp"
        "${_pkp}/world/terminal/pkp_terminal_keyboard.cpp"
        "${_pkp}/world/terminal/pkp_terminal_talk_screen.cpp"
        "${_pkp}/world/terminal/pkp_terminal_frame.cpp"
        "${_pkp}/world/terminal/pkp_terminal_frame_steps.cpp"
        "${_pkp}/world/terminal/pkp_terminal_activity.cpp"
        "${_pkp}/world/terminal/pkp_terminal_album.cpp"
        "${_pkp}/world/terminal/pkp_terminal_box.cpp"
        "${_pkp}/world/terminal/pkp_terminal_bubble_log.cpp"
        "${_pkp}/world/terminal/pkp_terminal_build_bubble.cpp"
        "${_pkp}/world/terminal/pkp_terminal_challenge_flags.cpp"
        "${_pkp}/world/terminal/pkp_terminal_character.cpp"
        "${_pkp}/world/terminal/pkp_terminal_carry.cpp"
        "${_pkp}/world/terminal/pkp_terminal_day.cpp"
        "${_pkp}/world/terminal/pkp_terminal_puppets.cpp"
        "${_pkp}/world/terminal/pkp_terminal_stands.cpp"
        "${_pkp}/world/terminal/pkp_terminal_hud.cpp"
        "${_pkp}/world/terminal/pkp_terminal_input.cpp"
        "${_pkp}/world/terminal/pkp_terminal_liquid.cpp"
        "${_pkp}/world/terminal/pkp_terminal_handy_bag.cpp"
        "${_pkp}/world/terminal/pkp_terminal_marks.cpp"
        "${_pkp}/world/terminal/pkp_terminal_own_file.cpp"
        "${_pkp}/world/terminal/pkp_terminal_menu.cpp"
        "${_pkp}/world/terminal/pkp_terminal_mode.cpp"
        "${_pkp}/world/terminal/pkp_terminal_moves.cpp"
        "${_pkp}/world/terminal/pkp_terminal_pc.cpp"
        "${_pkp}/world/terminal/pkp_terminal_photo_count.cpp"
        "${_pkp}/world/terminal/pkp_terminal_pp.cpp"
        "${_pkp}/world/terminal/pkp_terminal_story_drop.cpp"
        "${_pkp}/world/terminal/pkp_terminal_story_notices.cpp"
        "${_pkp}/world/terminal/pkp_terminal_daily_finds.cpp"
        "${_pkp}/world/terminal/pkp_terminal_town_name.cpp"
        "${_pkp}/world/terminal/pkp_terminal_talk.cpp"
        "${_pkp}/world/terminal/pkp_terminal_leave.cpp"
        "${_pkp}/world/terminal/pkp_terminal_notice.cpp"
        "${_pkp}/world/terminal/pkp_terminal_request_bubbles.cpp"
        "${_pkp}/world/terminal/pkp_terminal_roster.cpp"
        "${_pkp}/world/terminal/pkp_terminal_item_search.cpp"
        "${_pkp}/world/terminal/pkp_terminal_travel.cpp"
        "${_pkp}/world/terminal/pkp_terminal_tunnel.cpp"
        "${_pkp}/world/terminal/pkp_terminal_outbound.cpp"
        "${_pkp}/world/terminal/pkp_terminal_tunnel_session.cpp"
        "${_pkp}/world/terminal/pkp_terminal_habitats.cpp"
        "${_pkp}/world/terminal/pkp_terminal_world_items.cpp"
        "${_pkp}/world/terminal/pkp_terminal_item_requests.cpp"
        "${_pkp}/world/terminal/pkp_terminal_own_waits.cpp"
        "${_pkp}/world/terminal/pkp_terminal_reply_wait.cpp"
        "${_pkp}/world/terminal/pkp_terminal_ui_stores.cpp"
        "${_pkp}/world/terminal/pkp_terminal_wall.cpp"
        "${_pkp}/world/terminal/pkp_terminal_weather.cpp"
        "${_pkp}/world/terminal/pkp_terminal_writer_log.cpp"
        # kept display/apply modules
        "${_pkp}/world/client/pkp_world_apply.cpp"
        "${_pkp}/world/client/pkp_world_logs_reply.cpp"
        "${_pkp}/world/client/pkp_world_moments.cpp"
        "${_pkp}/world/client/pkp_world_own_player.cpp"
        "${_pkp}/world/client/pkp_world_remote_anim.cpp"
        "${_pkp}/world/client/pkp_world_replica.cpp"
        "${_pkp}/world/client/pkp_world_shared.cpp"
        "${_pkp}/world/client/pkp_world_state_check.cpp"
        "${_pkp}/world/client/pkp_world_thoughts.cpp"
        "${_pkp}/ui/pkp_screens.cpp"
        "${_pkp}/core/pkp_mods.cpp"
        # port display/render/input features
        "${_pkp}/render/pkp_render_info.cpp"
        "${_pkp}/render/pkp_render_size.cpp"
        "${_pkp}/render/pkp_dynres.cpp"
        "${_pkp}/render/pkp_render_targets.cpp"
        "${_pkp}/render/pkp_aspect.cpp"
        "${_pkp}/render/pkp_loading_backdrop.cpp"
        "${_pkp}/render/pkp_wide_text.cpp"
        "${_pkp}/render/pkp_frame_rate.cpp"
        "${_pkp}/render/pkp_gfx_heap.cpp"
        "${_pkp}/render/pkp_effect_targets.cpp"
        "${_pkp}/render/pkp_quality.cpp"
        "${_pkp}/render/pkp_taa.cpp"
        "${_pkp}/render/pkp_shoulder_camera.cpp"
        "${_pkp}/core/pkp_view_offset.cpp"
        "${_pkp}/render/pkp_view_projection.cpp"
        "${_pkp}/input/pkp_play.cpp"
        "${_pkp}/input/pkp_mouse_camera.cpp"
        "${_pkp}/input/pkp_photo_camera.cpp"
        "${_pkp}/input/pkp_mouse_mode.cpp"
        "${_pkp}/input/pkp_kbm.cpp"
        "${_pkp}/input/pkp_prompt_icons.cpp"
        "${_pkp}/input/pkp_baked_prompts.cpp"
        "${_pkp}/input/pkp_touch_mode.cpp"
        # the mouse pointer and the touch screen in the game's menus
        "${_pkp}/core/pkp_resident_census.cpp"
        "${_pkp}/input/pkp_touch.cpp"
        "${_pkp}/input/pkp_touch_controls.cpp"
        "${_pkp}/input/pkp_touch_icons.cpp"
        "${_pkp}/input/pkp_touch_move.cpp"
        "${_pkp}/input/pkp_touch_move_change.cpp"
        "${_pkp}/input/pkp_touch_photo.cpp"
        "${_pkp}/input/pkp_touch_pinch.cpp"
        "${_pkp}/input/pkp_touch_visibility.cpp"
        "${_pkp}/input/pkp_touch_world.cpp"
        "${_pkp}/ui/pkp_cross_guide.cpp"
        "${_pkp}/ui/pkp_menu.cpp"
        "${_pkp}/ui/pkp_menu_draw.cpp"
        "${_pkp}/ui/pkp_menu_in_game.cpp"
        "${_pkp}/ui/pkp_menu_pick.cpp"
        "${_pkp}/ui/pkp_menu_scan.cpp"
        "${_pkp}/ui/pkp_menu_scroll.cpp"
        "${_pkp}/ui/pkp_menu_touch.cpp"
        "${_pkp}/ui/pkp_menu_walk.cpp"
        "${_pkp}/ui/pkp_prompt_scale.cpp"
        "${_pkp}/ui/pkp_select.cpp"
        "${_pkp}/ui/pkp_touch_drag.cpp"
        "${_pkp}/ui/pkp_touch_feedback.cpp"
        "${_pkp}/ui/pkp_touch_guide.cpp"
        "${_pkp}/ui/pkp_touch_map.cpp"
        "${_pkp}/ui/pkp_touch_map_entries.cpp"
        "${_pkp}/ui/pkp_touch_map_prompts.cpp"
        "${_pkp}/ui/pkp_wheel_touch.cpp"
        # gameplay mods of the player's own character, as in solo
        "${_pkp}/input/pkp_aim.cpp"
        "${_pkp}/input/pkp_aim_debug.cpp"
        "${_pkp}/input/pkp_jump.cpp"
        # gameplay mods of the player's own screens, as in solo
        "${_pkp}/ui/pkp_craft.cpp"
        "${_pkp}/ui/pkp_key_guide.cpp"
        "${_pkp}/ui/pkp_sort.cpp"
        "${_pkp}/ui/pkp_title.cpp")
    target_link_libraries(nxrt_game_pkp_terminal PUBLIC nxrt_game_pkp_world_common PRIVATE nxrt_miniz)
    if(NXRT_TESTTOOLS)
        target_sources(nxrt_game_pkp_terminal PRIVATE
            "${_pkp}/test/pkp_test_bridge.cpp"
            "${_pkp}/test/pkp_test_bridge_probes.cpp")
        target_include_directories(nxrt_game_pkp_terminal PRIVATE "${_rt}/src/net")
    endif()
    if(PKP_RELEASE)
        target_compile_definitions(nxrt_game_pkp_terminal PRIVATE PKP_RELEASE=1)
    endif()
endif()

# The world server bot client (world/bot/pkp_world_bot.cpp): a headless player that speaks the world protocol, for scripted and
# person-run tests with more players than fit on one PC. No game, no GPU; built on request only, in no package.
add_executable(pkp_world_bot EXCLUDE_FROM_ALL
    "${_pkp}/world/bot/pkp_world_bot.cpp"
    "${_pkp}/world/bot/pkp_world_bot_intents.cpp"
    "${_pkp}/world/bot/pkp_world_bot_travel.cpp"
    "${_pkp}/world/bot/pkp_world_bot_view.cpp"
    "${_pkp}/world/proto/pkp_world_proto_kinds.cpp"
    "${_pkp}/world/proto/pkp_world_proto_handshake.cpp"
    "${_pkp}/world/proto/pkp_world_proto_entities.cpp"
    "${_pkp}/world/proto/pkp_world_proto_world.cpp"
    "${_pkp}/world/proto/pkp_world_proto_talk.cpp"
    "${_pkp}/world/proto/pkp_world_proto_game.cpp"
    "${_pkp}/world/proto/pkp_world_proto_travel.cpp"
    "${_pkp}/world/proto/pkp_world_proto_photo.cpp"
    "${_pkp}/world/proto/pkp_world_proto_moment.cpp"
    "${_pkp}/world/proto/pkp_world_proto_tunnel.cpp"
    "${_pkp}/world/proto/pkp_world_proto_character.cpp"
    "${_pkp}/world/proto/pkp_world_proto_event.cpp"
    "${_pkp}/world/proto/pkp_world_proto_roster.cpp")
target_include_directories(pkp_world_bot PRIVATE ${NXRT_GAME_PKP_INCLUDES})
target_link_libraries(pkp_world_bot PRIVATE nxrt)
target_compile_features(pkp_world_bot PRIVATE cxx_std_20)
