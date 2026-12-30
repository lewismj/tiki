#ifndef TIKI_NNUE_TESTS_H
#define TIKI_NNUE_TESTS_H


void test_nnue_feature_index_known_values();
void test_nnue_features_in_range_and_unique();
void test_nnue_feature_symmetry();
void test_nnue_evaluate_known_value();
void test_nnue_output_buckets();
void test_nnue_rejects_other_versions();
void test_nnue_rejects_large_skip_weights();
void test_nnue_file_keeps_hidden_weight_order();
void test_nnue_evaluate_colour_symmetric();
void test_nnue_save_load_round_trip();
void test_nnue_incremental_matches_refresh();
void test_nnue_threat_known_values();
void test_nnue_threats_in_range_and_unique();
void test_nnue_threat_symmetry();
void test_nnue_zero_threat_rows_change_nothing();
void test_nnue_threat_evaluate_colour_symmetric();
void test_nnue_threat_save_load_round_trip();
void test_nnue_threat_incremental_matches_refresh();
void test_nnue_output_simd_matches_scalar();
void test_nnue_output_reference_formula();
void test_nnue_refresh_matches_plain_sum();
void test_nnue_cache_rebuilt_for_new_network();
void test_nnue_setoption_evalfile();
void test_nnue_load_memory();
void test_nnue_embedded_network();
void test_material_network_values();
void test_datagen_output_format();
void test_datagen_binary_matches_text();
void test_datagen_binary_file();
void test_datagen_deterministic();
void test_datagen_book_index();
void test_datagen_book_start_position();
void test_datagen_discards_lopsided_openings();
void test_datagen_abandons_at_the_node_limit();
void test_datagen_abandoned_game_keeps_its_positions();
void test_datagen_hard_file();
void test_datagen_progress();
void test_quiet_filter();

#endif
