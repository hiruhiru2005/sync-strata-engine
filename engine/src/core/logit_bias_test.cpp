#include "strata/core/logit_bias.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>

int main() {
    std::vector<float> b;
    std::string err;
    auto check = [](bool ok) { if (!ok) { std::fprintf(stderr, "logit_bias parser regression\n"); std::exit(1); } };
    check(strata::core::parse_logit_bias("0:-100,2:1.25,3:-0.5", 4, b, err));
    check(b.size() == 4 && std::isinf(b[0]) && b[0] < 0 && b[1] == 0 && b[2] == 1.25f && b[3] == -0.5f);
    for (const char* text : {"", "0:", "0:NaN", "0:inf", "0:-101", "0:101", "4:0", "-1:0", "x:1",
                            "0:1,", "0:1,0:2", "0:1x", "0:-100,1:-100,2:-100,3:-100", "999999999999999999999:0"}) {
        check(!strata::core::parse_logit_bias(text, 4, b, err));
        check(b.empty());
    }
    std::string large;
    for (int i = 0; i < 103215; ++i) { if (i) large += ','; large += std::to_string(i) + ":-100"; }
    check(strata::core::parse_logit_bias(large, 248320, b, err));
    check(std::isinf(b[103214]) && b[103215] == 0 && b.size() == 248320);

    // ---- QuantLab (12/06) the script guard ----
    using strata::core::ScriptGuard;
    ScriptGuard g;
    check(strata::core::parse_script_guard("1:0:3:32:3", g, err));
    check(g.need == 1 && g.spare == 0 && g.bias == 3.0f && g.window == 32 && g.release == 3 && g.on());
    check(strata::core::parse_script_guard("5:2:0.5:0:0", g, err));
    check(g.need == 5 && g.spare == 2 && g.bias == 0.5f && g.window == 0 && g.release == 0 && g.on());
    check(strata::core::parse_script_guard("255:255:100:4096:4096", g, err));
    for (const char* text : {"", "1", "1:0", "1:0:3", "1:0:3:32", "1:0:3:32:3:1", "0:0:3:32:3", "256:0:3:32:3", "1:256:3:32:3",
                            "1:0:0:32:3", "1:0:-3:32:3", "1:0:nan:32:3", "1:0:inf:32:3", "1:0:101:32:3", "1:0:3:4097:3",
                            "1:0:3:32:4097", "1:0:3:32:3x", " 1:0:3:32:3", "1:0:3:-1:3", "+1:0:3:32:3", "1::3:32:3", "a:0:3:32:3"}) {
        check(!strata::core::parse_script_guard(text, g, err));
        check(!g.on());
    }

    // a table of 8 tokens: bit 0 = class "A", bit 1 = "B", bit 2 = "C"; 0xFF = says nothing
    //                      id:  0     1     2     3     4     5     6     7
    const uint8_t cls[8] = {0xFF, 0x01, 0x02, 0x04, 0x03, 0x06, 0x07, 0xFF};
    check(strata::core::parse_script_guard("1:0:3:4:2", g, err));   // keep the reply in A: lowers 2 (B), 3 (C), 5 (B|C)
    check(!strata::core::guard_token(cls, 0, 8, g) && !strata::core::guard_token(cls, 1, 8, g) && strata::core::guard_token(cls, 2, 8, g) &&
          strata::core::guard_token(cls, 3, 8, g) && !strata::core::guard_token(cls, 4, 8, g) && strata::core::guard_token(cls, 5, 8, g) &&
          !strata::core::guard_token(cls, 6, 8, g) && !strata::core::guard_token(cls, 7, 8, g));
    check(!strata::core::guard_token(cls, -1, 8, g) && !strata::core::guard_token(cls, 8, 8, g));   // a pad id, an id past the table
    std::vector<float> own, out;
    check(strata::core::guard_bias(cls, 8, g, own, out) == 3);
    check(out.size() == 8 && out[0] == 0 && out[1] == 0 && out[2] == -3.0f && out[3] == -3.0f && out[4] == 0 && out[5] == -3.0f &&
          out[6] == 0 && out[7] == 0);
    check(strata::core::parse_logit_bias("1:2.5,2:1,3:-100", 8, own, err));   // the request's own bias stays underneath
    check(strata::core::guard_bias(cls, 8, g, own, out) == 3);
    check(out[1] == 2.5f && out[2] == -2.0f && std::isinf(out[3]) && out[3] < 0 && out[5] == -3.0f && out[0] == 0);
    ScriptGuard gs;
    check(strata::core::parse_script_guard("1:4:3:4:2", gs, err));   // C is spared (the request's own text holds C): only 2 is lowered
    check(!strata::core::guard_token(cls, 3, 8, gs) && !strata::core::guard_token(cls, 5, 8, gs) && strata::core::guard_token(cls, 2, 8, gs));
    check(strata::core::guard_bias(cls, 8, gs, {}, out) == 1 && out[2] == -3.0f && out[3] == 0 && out[5] == 0);
    check(strata::core::parse_script_guard("7:0:3:4:2", gs, err));   // a class set that every classed token can be written in: nothing lowered
    check(strata::core::guard_bias(cls, 8, gs, {}, out) == 0);

    // released rows: window 4, release 2 (g).  tail = what the reply wrote; win[0] = the fed-back head, win[1..] = the drafts
    {
        const int32_t tail[] = {1, 1, 2, 1};          // one lowered token (2) three back
        const int32_t win[] = {1, 3, 1, 1, 1, 1};     // row 1 follows a second lowered token (3)
        // row 0: last 4 of {1,1,2,1,1}       = 1,2,1,1   -> 1 hit   -> guarded
        // row 1: last 4 of {..,2,1,1,3}      = 2,1,1,3   -> 2 hits  -> released
        // row 2: last 4 of {..,1,1,3,1}      = 1,1,3,1   -> 1 hit   -> guarded
        // rows 3..5: 1 hit, 1 hit (3 leaves at row 5: 0)
        check(strata::core::guard_release_rows(cls, 8, g, tail, 4, win, 6) == 0x2u);
        const int32_t win2[] = {2, 2, 2, 1, 1, 1, 1};   // rows 0..: hits 2,3,3,3(2,2,2,1),2,1,0 -> released rows 0..4
        check(strata::core::guard_release_rows(cls, 8, g, tail, 4, win2, 7) == 0x1Fu);
        check(strata::core::guard_release_rows(cls, 8, g, nullptr, 0, win2, 7) == 0x1Eu);   // no tail: row 0 has 1 hit (the head alone)
        check(strata::core::guard_release_rows(nullptr, 8, g, tail, 4, win2, 7) == 0u);      // no table
        ScriptGuard never = g;
        never.release = 0;
        check(strata::core::guard_release_rows(cls, 8, never, tail, 4, win2, 7) == 0u);      // release 0 = never released
        never = g;
        never.window = 0;
        check(strata::core::guard_release_rows(cls, 8, never, tail, 4, win2, 7) == 0u);
        // the rows do not depend on how the reply is cut into windows: one window of 7 rows against seven windows of 1 row
        std::vector<int32_t> hist(tail, tail + 4);
        uint32_t one_by_one = 0;
        for (int t = 0; t < 7; ++t) {
            if (strata::core::guard_release_rows(cls, 8, g, hist.data(), (int64_t) hist.size(), win2 + t, 1) & 1u) one_by_one |= 1u << t;
            hist.push_back(win2[t]);
        }
        check(one_by_one == 0x1Fu);
        // a pad id (-1) and an id past the table count as plain tokens
        const int32_t win3[] = {-1, 2, 99, 2};
        check(strata::core::guard_release_rows(cls, 8, g, nullptr, 0, win3, 4) == 0x8u);
    }
    // a batch window: rows of two slots interleaved; each row counts its own slot's tokens only
    {
        const int rows[] = {0, 1, 0, 1, 0};
        const int32_t toks[] = {2, 1, 2, 1, 1};
        const int32_t tail0[] = {1, 1};
        const int32_t tail1[] = {3, 2, 1};
        check(!strata::core::guard_release_slot_row(cls, 8, g, rows, toks, 0, tail0, 2));   // slot 0: 1,1,2      -> 1 hit
        check(strata::core::guard_release_slot_row(cls, 8, g, rows, toks, 1, tail1, 3));    // slot 1: 3,2,1,1    -> 2 hits
        check(strata::core::guard_release_slot_row(cls, 8, g, rows, toks, 2, tail0, 2));    // slot 0: 1,1,2,2    -> 2 hits
        check(!strata::core::guard_release_slot_row(cls, 8, g, rows, toks, 3, tail1, 3));   // slot 1: 2,1,1,1    -> 1 hit
        check(strata::core::guard_release_slot_row(cls, 8, g, rows, toks, 4, tail0, 2));    // slot 0: 1,2,2,1    -> 2 hits
        check(!strata::core::guard_release_slot_row(nullptr, 8, g, rows, toks, 4, tail0, 2));
        // the batch rows are the solo window's rows, slot by slot: slot 0 alone (its tokens 2,2,1 after tail0) as a solo window
        const int32_t solo0[] = {2, 2, 1};
        const uint32_t solo = strata::core::guard_release_rows(cls, 8, g, tail0, 2, solo0, 3);
        const int at0[] = {0, 2, 4};
        for (int j = 0; j < 3; ++j)
            check(strata::core::guard_release_slot_row(cls, 8, g, rows, toks, at0[j], tail0, 2) == (((solo >> j) & 1u) != 0));
        // a slot reading its turn: its first rows feed prompt tokens before the reply (skip) - not counted, never released
        const int rd_rows[] = {0, 0, 0, 0, 0};
        const int32_t rd_toks[] = {2, 2, 2, 1, 2};   // three prompt tokens, the last prompt token (the fed-back head), a draft
        check(strata::core::guard_release_slot_row(cls, 8, g, rd_rows, rd_toks, 3, nullptr, 0, 0));    // counted whole: 2,2,2,1 -> 3 hits
        check(!strata::core::guard_release_slot_row(cls, 8, g, rd_rows, rd_toks, 3, nullptr, 0, 3));   // the reply alone: 1       -> 0 hits
        check(!strata::core::guard_release_slot_row(cls, 8, g, rd_rows, rd_toks, 4, nullptr, 0, 3));   // 1,2 -> 1 hit
        check(!strata::core::guard_release_slot_row(cls, 8, g, rd_rows, rd_toks, 2, nullptr, 0, 3));   // a prompt row
        check(!strata::core::guard_release_slot_row(cls, 8, g, rd_rows, rd_toks, 4, nullptr, 0, 5));   // every row a prompt row
        check(strata::core::guard_release_slot_row(cls, 8, g, rd_rows, rd_toks, 4, nullptr, 0, 2));    // 2,1,2 -> 2 hits
    }
    // --token-classes FILE: exactly one byte per token id, or no table
    {
        const std::string path = (std::filesystem::temp_directory_path() /
                                  ("strata_logit_bias_test_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".bin")).string();
        std::FILE* f = std::fopen(path.c_str(), "wb");
        check(f != nullptr && std::fwrite(cls, 1, 8, f) == 8);
        std::fclose(f);
        std::vector<uint8_t> table;
        check(strata::core::load_token_classes(path, 8, table, err) && table.size() == 8 && std::equal(table.begin(), table.end(), cls));
        for (int vocab : {0, 7, 9, 248320}) {   // another size than the vocabulary's: refused, with the reason
            err.clear();
            check(!strata::core::load_token_classes(path, vocab, table, err) && table.empty() && !err.empty());
        }
        std::filesystem::remove(path);
        err.clear();
        check(!strata::core::load_token_classes(path, 8, table, err) && table.empty() && !err.empty());   // no such file
    }
    // A table the server wrote from a real tokenizer (terminal/serve/script_guard.py): STRATA_TEST_TOKEN_CLASSES names the files
    // (';' between them).  Each loads at its own size, and the guarded array lowers exactly the tokens outside the class.  The
    // Qwen4 (Melc) and Flash-Next (Sync) vocabularies are one - 248,320 tokens - whose known ids are checked too.
    if (const char* e = std::getenv("STRATA_TEST_TOKEN_CLASSES"); e != nullptr && *e != '\0') {
        std::string all = e;
        for (size_t at = 0; at <= all.size();) {
            const size_t end = std::min(all.find(';', at), all.size());
            const std::string path = all.substr(at, end - at);
            at = end + 1;
            if (path.empty()) continue;
            std::error_code ec;
            const auto size = std::filesystem::file_size(path, ec);
            check(!ec && size > 0 && size < (1u << 30));
            const int vocab = (int) size;
            std::vector<uint8_t> table;
            check(strata::core::load_token_classes(path, vocab, table, err));
            long long lowered[4] = {0, 0, 0, 0};
            for (int k = 0; k < 4; ++k) {
                ScriptGuard real;
                check(strata::core::parse_script_guard(std::to_string(1 << k) + ":0:3:32:3", real, err));
                long long want = 0;
                for (int v = 0; v < vocab; ++v) want += table[(size_t) v] != 0xFF && (table[(size_t) v] & (1 << k)) == 0;
                std::vector<float> own_bias((size_t) vocab, 0.0f), guarded;
                own_bias[(size_t) vocab / 2] = 1.5f;
                lowered[k] = strata::core::guard_bias(table.data(), vocab, real, own_bias, guarded);
                check(lowered[k] == want && want > 0 && want < vocab && guarded.size() == (size_t) vocab);
                for (int v = 0; v < vocab; ++v)
                    check(guarded[(size_t) v] == own_bias[(size_t) v] - (strata::core::guard_token(table.data(), v, vocab, real) ? 3.0f : 0.0f));
            }
            if (vocab == 248320) {   // ids of the Qwen4 / Flash-Next vocabulary
                ScriptGuard ja, hans, ko, ja_hans;
                check(strata::core::parse_script_guard("1:0:3:32:3", ja, err) && strata::core::parse_script_guard("2:0:3:32:3", hans, err) &&
                      strata::core::parse_script_guard("8:0:3:32:3", ko, err) && strata::core::parse_script_guard("1:6:3:32:3", ja_hans, err));
                const int32_t ni_hao = 109266, konnichiwa = 85951, zhe_s = 95854, zhe_t = 96608, han_ko = 22836, guo = 95871;
                check(strata::core::guard_token(table.data(), ni_hao, vocab, ja) && strata::core::guard_token(table.data(), zhe_s, vocab, ja) &&
                      strata::core::guard_token(table.data(), han_ko, vocab, ja));
                check(!strata::core::guard_token(table.data(), konnichiwa, vocab, ja) && !strata::core::guard_token(table.data(), zhe_t, vocab, ja) &&
                      !strata::core::guard_token(table.data(), guo, vocab, ja));
                check(strata::core::guard_token(table.data(), konnichiwa, vocab, hans) && strata::core::guard_token(table.data(), zhe_t, vocab, hans) &&
                      !strata::core::guard_token(table.data(), zhe_s, vocab, hans) && !strata::core::guard_token(table.data(), ni_hao, vocab, hans));
                check(strata::core::guard_token(table.data(), konnichiwa, vocab, ko) && !strata::core::guard_token(table.data(), han_ko, vocab, ko));
                // a Japanese request that hands over Chinese text spares it: the Chinese tokens stay, Korean is still lowered
                check(!strata::core::guard_token(table.data(), ni_hao, vocab, ja_hans) && !strata::core::guard_token(table.data(), zhe_s, vocab, ja_hans) &&
                      strata::core::guard_token(table.data(), han_ko, vocab, ja_hans));
                // a reply that writes the lowered tokens on purpose lets go of the guard, and takes it back once they are fewer
                const int32_t reply[] = {konnichiwa, ni_hao, zhe_s, ni_hao, konnichiwa, konnichiwa};
                ScriptGuard ja4;   // a window of 4 reply tokens
                check(strata::core::parse_script_guard("1:0:3:4:3", ja4, err));
                check(strata::core::guard_release_rows(table.data(), vocab, ja, nullptr, 0, reply, 6) == 0x38u);    // rows 3, 4, 5
                check(strata::core::guard_release_rows(table.data(), vocab, ja4, nullptr, 0, reply, 6) == 0x18u);   // rows 3, 4; row 5 is guarded again
            }
            std::printf("logit_bias_test: %s: %d tokens; a guard that keeps ja lowers %lld, hans %lld, hant %lld, ko %lld\n", path.c_str(), vocab,
                        lowered[0], lowered[1], lowered[2], lowered[3]);
        }
    }
    // ---- QuantLab (12/07) the word guard ----
    {
        using strata::core::WordGuard;
        using strata::core::kMarkWord;
        using strata::core::kMarkAfter;
        using strata::core::kMarkNeutral;
        WordGuard w;
        check(strata::core::parse_word_guard("3", w, err) && w.bias == 3.0f && w.on());
        check(strata::core::parse_word_guard("0.5", w, err) && w.bias == 0.5f);
        check(strata::core::parse_word_guard("100", w, err) && w.bias == 100.0f);
        for (const char* text : {"", "0", "-3", "nan", "inf", "101", "3x", " 3", "+3", "3:1", "a"}) {
            check(!strata::core::parse_word_guard(text, w, err));
            check(!w.on());
        }
        // a table of 8 tokens:  id:  0  1          2           3             4  5          6           7
        const uint8_t marks[8] =     {0, kMarkWord, kMarkAfter, kMarkNeutral, 0, kMarkWord, kMarkAfter, kMarkNeutral};
        check(strata::core::mark_token(marks, 1, 8, kMarkWord) && !strata::core::mark_token(marks, 2, 8, kMarkWord) &&
              !strata::core::mark_token(marks, -1, 8, kMarkWord) && !strata::core::mark_token(marks, 8, 8, kMarkWord));
        check(strata::core::parse_word_guard("3", w, err));
        std::vector<float> guarded(8, 0.0f), low;
        guarded[1] = -3.0f;                                     // (a token the script guard lowered already)
        guarded[5] = -std::numeric_limits<float>::infinity();   // (a token the request banned)
        guarded[4] = 2.5f;
        check(strata::core::word_guard_bias(marks, 8, w, guarded, low) == 2);
        check(low.size() == 8 && low[0] == 0 && low[1] == -6.0f && low[2] == 0 && low[3] == 0 && low[4] == 2.5f && std::isinf(low[5]) &&
              low[5] < 0 && low[6] == 0 && low[7] == 0);
        const uint8_t none[8] = {0, 0, kMarkAfter, kMarkNeutral, 0, 0, 0, 0};
        check(strata::core::word_guard_bias(none, 8, w, guarded, low) == 0 && low.empty());              // no word is marked
        check(strata::core::word_guard_bias(marks, 8, w, {}, low) == 0 && low.empty());                  // no guarded array
        check(strata::core::word_guard_bias(nullptr, 8, w, guarded, low) == 0 && low.empty());           // no table
        check(strata::core::word_guard_bias(marks, 8, WordGuard{}, guarded, low) == 0 && low.empty());   // off
        // wkeep=: the kept word tokens read the guarded array again; any other id is left as it is
        std::vector<int32_t> keep;
        check(strata::core::parse_word_keep("", 8, keep, err) && keep.empty());
        check(strata::core::parse_word_keep("1", 8, keep, err) && keep == std::vector<int32_t>{1});
        check(strata::core::parse_word_keep("1,5,2,0,1,7", 8, keep, err) && keep == (std::vector<int32_t>{1, 5, 2, 0, 1, 7}));
        for (const char* text : {",", "1,", ",1", "1,,5", "8", "-1", "1;5", "1 5", "x", "+1", "1,5x", "99999999999999999999"}) {
            keep = {3};
            check(!strata::core::parse_word_keep(text, 8, keep, err) && keep.empty());
        }
        {
            std::string many;   // kWordKeepMax ids pass, one more does not
            for (size_t i = 0; i < strata::core::kWordKeepMax; ++i) many += (i ? ",1" : "1");
            check(strata::core::parse_word_keep(many, 8, keep, err) && keep.size() == strata::core::kWordKeepMax);
            check(!strata::core::parse_word_keep(many + ",1", 8, keep, err) && keep.empty());
        }
        check(strata::core::word_guard_bias(marks, 8, w, guarded, low) == 2);
        check(strata::core::parse_word_keep("1,2,3,4", 8, keep, err));
        check(strata::core::word_guard_keep(marks, 8, guarded, keep, low) == 1);   // 1 is a word: back to -3 (the script guard's)
        check(low[1] == -3.0f && std::isinf(low[5]) && low[5] < 0 && low[2] == 0 && low[3] == 0 && low[4] == 2.5f);
        check(strata::core::word_guard_keep(marks, 8, guarded, keep, low) == 0);   // twice: nothing more to put back
        check(strata::core::parse_word_keep("5", 8, keep, err));
        check(strata::core::word_guard_keep(marks, 8, guarded, keep, low) == 0 && std::isinf(low[5]) && low[5] < 0);   // a ban stays
        check(strata::core::word_guard_keep(nullptr, 8, guarded, keep, low) == 0);                  // no table
        std::vector<float> short_out(4, 0.0f);
        check(strata::core::word_guard_keep(marks, 8, guarded, keep, short_out) == 0);              // not this vocabulary's array
        // lowered rows.  tail = what the reply wrote; win[0] = the fed-back head, win[1..] = the drafts; row t's token follows win[t]
        const int32_t tail[] = {0, 2};                    // ... its last token ends CJK text
        const int32_t win[] = {3, 1, 2, 3, 3, 0, 3, 6};
        // row 0: fed 3 (punctuation) after the tail's 2 (CJK end) -> lowered      row 4: fed 3 after 3 (punctuation twice) -> not
        // row 1: fed 1 (a word)                                   -> not          row 5: fed 0                             -> not
        // row 2: fed 2 (CJK end)                                  -> lowered      row 6: fed 3 after 0                     -> not
        // row 3: fed 3 (punctuation) after 2                      -> lowered      row 7: fed 6 (CJK end)                   -> lowered
        check(strata::core::word_guard_rows(marks, 8, tail, 2, win, 8) == 0x8Du);
        check(strata::core::word_guard_rows(marks, 8, nullptr, 0, win, 8) == 0x8Cu);   // no tail: row 0's punctuation follows nothing
        const int32_t tail0[] = {2, 0};
        check(strata::core::word_guard_rows(marks, 8, tail0, 2, win, 8) == 0x8Cu);     // the tail's last is no CJK end
        check(strata::core::word_guard_rows(nullptr, 8, tail, 2, win, 8) == 0u);       // no table
        const int32_t pad[] = {-1, 8, 2};
        check(strata::core::word_guard_rows(marks, 8, tail, 2, pad, 3) == 0x4u);       // a pad id and an id past the table mark nothing
        uint32_t one_by_one = 0;   // window by window = token by token: drafting cannot change a row
        std::vector<int32_t> hist(tail, tail + 2);
        for (int t = 0; t < 8; ++t) {
            if (strata::core::word_guard_rows(marks, 8, hist.data(), (int64_t) hist.size(), win + t, 1) & 1u) one_by_one |= 1u << t;
            hist.push_back(win[t]);
        }
        check(one_by_one == 0x8Du);
        // A table the server wrote from a real tokenizer (terminal/serve/script_guard.py, token_marks): STRATA_TEST_TOKEN_MARKS
        // names the files (';' between them).  Each loads at its own size, marks words and CJK ends, and no token is two things.
        if (const char* e = std::getenv("STRATA_TEST_TOKEN_MARKS"); e != nullptr && *e != '\0') {
            std::string all = e;
            for (size_t at = 0; at <= all.size();) {
                const size_t end = std::min(all.find(';', at), all.size());
                const std::string path = all.substr(at, end - at);
                at = end + 1;
                if (path.empty()) continue;
                std::error_code ec;
                const auto size = std::filesystem::file_size(path, ec);
                check(!ec && size > 0 && size < (1u << 30));
                const int vocab = (int) size;
                std::vector<uint8_t> table;
                check(strata::core::load_token_classes(path, vocab, table, err));
                long long n_word = 0, n_after = 0, n_neutral = 0, n_two = 0, n_other = 0;
                for (const uint8_t m : table) {
                    n_word += (m & kMarkWord) != 0;
                    n_after += (m & kMarkAfter) != 0;
                    n_neutral += (m & kMarkNeutral) != 0;
                    n_two += m != 0 && (m & (m - 1)) != 0;
                    n_other += (m & ~(kMarkWord | kMarkAfter | kMarkNeutral)) != 0;
                }
                check(n_word > 1000 && n_after > 1000 && n_neutral > 10 && n_two == 0 && n_other == 0);
                std::vector<float> own_bias((size_t) vocab, 0.0f), lowered;
                check(strata::core::word_guard_bias(table.data(), vocab, w, own_bias, lowered) == n_word);
                for (int v = 0; v < vocab; ++v) check(lowered[(size_t) v] == ((table[(size_t) v] & kMarkWord) != 0 ? -3.0f : 0.0f));
                std::printf("logit_bias_test: %s: %d tokens; %lld words, %lld CJK ends, %lld tokens of punctuation alone\n", path.c_str(), vocab,
                            n_word, n_after, n_neutral);
            }
        }
    }
    // ---- QuantLab (12/07) the script guard's UTF-8 pieces ----
    {
        // A table of 12 tokens: 0 "a", 1 [E4 BD], 2 [A0], 3 [95], 4 [E4], 5 [BD], 6 [BD A0], 7 [A0 E5], 8 [EA B0], 9 [80], 10 [B0],
        // 11 [EA].  你 = E4 BD A0 (hans|hant), 何 = E4 BD 95 (every class), U+AC00..U+AC3F (EA B0 xx) hangul (ko); the rest says nothing.
        auto lead = [](std::initializer_list<uint32_t> b, bool rest) {
            uint32_t v = (uint32_t) b.size() | (rest ? strata::core::kPieceRest : 0u);
            int k = 1;
            for (const uint32_t x : b) v |= x << (8 * k++);
            return v;
        };
        auto tail = [](std::initializer_list<uint32_t> b) {
            uint32_t v = (uint32_t) b.size();
            int k = 1;
            for (const uint32_t x : b) v |= x << (8 * k++);
            return v;
        };
        struct E { uint32_t id, lead, tail; };
        const std::vector<E> entries = {
            {1, 0, tail({0xE4, 0xBD})}, {2, lead({0xA0}, false), 0}, {3, lead({0x95}, false), 0}, {4, 0, tail({0xE4})},
            {5, lead({0xBD}, false), 0}, {6, lead({0xBD, 0xA0}, false), 0}, {7, lead({0xA0}, true), tail({0xE5})},
            {8, 0, tail({0xEA, 0xB0})}, {9, lead({0x80}, false), 0}, {10, lead({0xB0}, false), 0}, {11, 0, tail({0xEA})}};
        std::vector<uint8_t> cps(65536, 0xFF);
        cps[0x4F60] = 0x06;
        cps[0x4F55] = 0x0F;
        for (int c = 0xAC00; c <= 0xAC3F; ++c) cps[(size_t) c] = 0x08;
        auto write_table = [&](const std::string& path, uint32_t vocab, const std::vector<E>& es, size_t cut, const char* magic) {
            std::vector<uint8_t> b(magic, magic + 4);
            auto put = [&b](uint32_t v) { for (int k = 0; k < 4; ++k) b.push_back((uint8_t) (v >> (8 * k))); };
            put(vocab);
            put((uint32_t) es.size());
            for (const E& e : es) { put(e.id); put(e.lead); put(e.tail); }
            b.insert(b.end(), cps.begin(), cps.end() - (std::ptrdiff_t) cut);
            std::FILE* f = std::fopen(path.c_str(), "wb");
            check(f != nullptr && std::fwrite(b.data(), 1, b.size(), f) == b.size());
            std::fclose(f);
        };
        const std::string dir = std::filesystem::temp_directory_path().string();
        const std::string good = dir + "/strata-logit-bias-test-pieces.bin", bad = dir + "/strata-logit-bias-test-pieces-bad.bin";
        write_table(good, 12, entries, 0, "SGP1");
        strata::core::GuardPieces P;
        check(strata::core::load_token_pieces(good, 12, P, err));
        check(P.on() && P.cont.size() == 7 && P.lead[2] == lead({0xA0}, false) && P.tail[1] == tail({0xE4, 0xBD}));
        check(P.or2[((0xEA & 0x0F) << 6) | (0xB0 & 0x3F)] == 0x08 && P.or2[((0xE4 & 0x0F) << 6) | (0xBD & 0x3F)] == 0xFF);
        // what a file must be
        strata::core::GuardPieces Q;
        check(!strata::core::load_token_pieces(good, 13, Q, err) && !Q.on());                 // another vocabulary
        write_table(bad, 12, entries, 1, "SGP1");
        check(!strata::core::load_token_pieces(bad, 12, Q, err));                             // a class short
        write_table(bad, 12, entries, 0, "SGP2");
        check(!strata::core::load_token_pieces(bad, 12, Q, err));                             // another format
        std::vector<E> twice = entries;
        twice.push_back({2, lead({0xA0}, false), 0});
        write_table(bad, 12, twice, 0, "SGP1");
        check(!strata::core::load_token_pieces(bad, 12, Q, err));                             // an id twice
        // id 3's entry made wrong: not a continuation byte, not a lead byte, a whole character, an id past the table, nothing, a stray bit
        for (const E& wrong : {E{3, lead({0x41}, false), 0}, E{3, 0, tail({0x41})}, E{3, 0, tail({0xE4, 0xBD, 0xA0})}, E{12, 0, tail({0xE4})},
                               E{3, 0, 0}, E{3, 0x10u | lead({0x95}, false), 0}}) {
            std::vector<E> es = entries;
            es[2] = wrong;
            write_table(bad, 12, es, 0, "SGP1");
            check(!strata::core::load_token_pieces(bad, 12, Q, err));
        }
        std::remove(bad.c_str());
        std::remove(good.c_str());
        check(!strata::core::load_token_pieces(bad, 12, Q, err));                             // no file
        // the unfinished character
        const uint32_t E4BD = tail({0xE4, 0xBD}), E4 = tail({0xE4}), E5 = tail({0xE5}), EAB0 = tail({0xEA, 0xB0}), EA = tail({0xEA});
        check(strata::core::piece_next(P, 0, 1) == E4BD && strata::core::piece_next(P, E4BD, 2) == 0 && strata::core::piece_next(P, E4BD, 7) == E5);
        check(strata::core::piece_next(P, E4, 5) == E4BD && strata::core::piece_next(P, E4, 6) == 0 && strata::core::piece_next(P, E4, 7) == E5);
        check(strata::core::piece_next(P, 0, 2) == 0 && strata::core::piece_next(P, E4BD, 0) == 0 && strata::core::piece_next(P, E4BD, 4) == E4);
        check(strata::core::piece_next(P, E4BD, -1) == 0 && strata::core::piece_next(P, E4BD, 12) == 0);
        const int32_t s1[] = {0, 1}, s2[] = {0, 1, 2}, s3[] = {4, 5}, s4[] = {2}, s5[] = {1, 7}, s6[] = {11, 10}, s7[] = {4, 5, 5, 5, 5};
        check(strata::core::piece_pending(P, s1, 2) == E4BD && strata::core::piece_pending(P, s2, 3) == 0 && strata::core::piece_pending(P, s3, 2) == E4BD);
        check(strata::core::piece_pending(P, s4, 1) == 0 && strata::core::piece_pending(P, s5, 2) == E5 && strata::core::piece_pending(P, s6, 2) == EAB0);
        check(strata::core::piece_pending(P, s7, 5) == 0 && strata::core::piece_pending(P, s7, 3) == 0 && strata::core::piece_pending(P, nullptr, 0) == 0);
        // what a row lowers: keep the reply in ja (class 1)
        strata::core::ScriptGuard ja;
        check(strata::core::parse_script_guard("1:0:3:32:3", ja, err));
        std::vector<int32_t> low;
        strata::core::piece_lowered(P, nullptr, 12, ja, E4BD, low);
        check((low == std::vector<int32_t>{2, 7}));          // A0 finishes 你 (also with E5 after it); 95 finishes 何, BD and 80 say nothing
        strata::core::piece_lowered(P, nullptr, 12, ja, E4, low);
        check((low == std::vector<int32_t>{6}));             // BD A0 finishes 你; BD alone can still become 何
        strata::core::piece_lowered(P, nullptr, 12, ja, EA, low);
        check((low == std::vector<int32_t>{10}));            // B0 leads only to hangul: a dead start
        strata::core::piece_lowered(P, nullptr, 12, ja, EAB0, low);
        check((low == std::vector<int32_t>{2, 3, 5, 6, 7, 9, 10}));   // every finish of EA B0 is hangul (U+AC00..U+AC3F)
        strata::core::piece_lowered(P, nullptr, 12, ja, E5, low);
        check(low.empty());                                  // nothing of E5 xx has a class here
        strata::core::ScriptGuard ko, spared, off;
        check(strata::core::parse_script_guard("8:0:3:32:3", ko, err) && strata::core::parse_script_guard("1:2:3:32:3", spared, err));
        strata::core::piece_lowered(P, nullptr, 12, ko, EAB0, low);
        check((low == std::vector<int32_t>{}));              // hangul kept
        strata::core::piece_lowered(P, nullptr, 12, ko, E4BD, low);
        check((low == std::vector<int32_t>{2, 7}));          // 你 is not ko
        strata::core::piece_lowered(P, nullptr, 12, spared, E4BD, low);
        check(low.empty());                                  // hans spared: 你 kept
        strata::core::piece_lowered(P, nullptr, 12, off, E4BD, low);
        check(low.empty());                                  // no guard
        uint8_t tcls[12];
        std::fill(tcls, tcls + 12, 0xFF);
        tcls[7] = 0x02;                                      // the class table lowers token 7 already: not twice
        strata::core::piece_lowered(P, tcls, 12, ja, E4BD, low);
        check((low == std::vector<int32_t>{2}));
        // a solo window: row t follows the tail then win[0..t]
        const int32_t tl0[] = {0}, win[] = {1, 2, 4, 6, 11, 10};
        std::vector<int32_t> idx;
        check(strata::core::guard_piece_rows(P, nullptr, 12, ja, tl0, 1, win, 5, 0, 0, idx) == 4);
        check((idx == std::vector<int32_t>{0 * 12 + 2, 0 * 12 + 7, 2 * 12 + 6, 4 * 12 + 10}));   // row 0 after E4 BD, row 2 after E4, row 4 after EA
        idx.clear();
        check(strata::core::guard_piece_rows(P, nullptr, 12, ja, tl0, 1, win, 5, 0x4u, 3, idx) == 3);   // row 2 released; rows from 3
        check((idx == std::vector<int32_t>{3 * 12 + 2, 3 * 12 + 7, 7 * 12 + 10}));
        idx.clear();
        check(strata::core::guard_piece_rows(P, nullptr, 12, ja, tl0, 1, win, 6, 0, 0, idx) == 11);     // row 5 after EA B0: all 7
        check(idx.size() == 11 && idx[4] == 5 * 12 + 2 && idx[10] == 5 * 12 + 10);
        idx.clear();
        const int32_t tl1[] = {0, 4};                        // the tail ends unfinished: row 0 (after BD) follows E4 BD
        const int32_t win1[] = {5};
        check(strata::core::guard_piece_rows(P, nullptr, 12, ja, tl1, 2, win1, 1, 0, 0, idx) == 2 && (idx == std::vector<int32_t>{2, 7}));
        idx.clear();
        check(strata::core::guard_piece_rows(P, nullptr, 12, off, tl0, 1, win, 6, 0, 0, idx) == 0 && idx.empty());
        // drafting cannot change a row: the window at once = token by token
        std::vector<int32_t> at_once, one_by_one;
        strata::core::guard_piece_rows(P, nullptr, 12, ja, tl0, 1, win, 6, 0, 0, at_once);
        std::vector<int32_t> hist(tl0, tl0 + 1);
        for (int t = 0; t < 6; ++t) {
            strata::core::guard_piece_rows(P, nullptr, 12, ja, hist.data(), (int64_t) hist.size(), win + t, 1, 0, t, one_by_one);
            hist.push_back(win[t]);
        }
        check(at_once == one_by_one);
        // a batch window: rows 0, 2 feed slot 0; rows 1, 3 feed slot 1
        const int rows[] = {0, 1, 0, 1};
        const int32_t toks[] = {1, 4, 2, 5};
        check(strata::core::guard_piece_slot_row(P, rows, toks, 0, nullptr, 0) == E4BD);
        check(strata::core::guard_piece_slot_row(P, rows, toks, 1, nullptr, 0) == E4);
        check(strata::core::guard_piece_slot_row(P, rows, toks, 2, nullptr, 0) == 0);
        check(strata::core::guard_piece_slot_row(P, rows, toks, 3, nullptr, 0) == E4BD);
        check(strata::core::guard_piece_slot_row(P, rows, toks, 1, nullptr, 0, 1) == 0);    // slot 1's first row feeds its prompt
        check(strata::core::guard_piece_slot_row(P, rows, toks, 3, nullptr, 0, 1) == 0);    // its reply begins with BD: stray
        const int32_t stail[] = {4};
        check(strata::core::guard_piece_slot_row(P, rows, toks, 2, stail, 1) == 0 && strata::core::guard_piece_slot_row(P, rows, toks, 0, stail, 1) == E4BD);
        // A table the server wrote from a real tokenizer (script_guard.py, token_pieces): STRATA_TEST_TOKEN_PIECES names the files
        // (';' between them), each with its vocabulary's size after a '@' (path@248320).  The route [E4 BD] + [A0] to 你 is lowered
        // under a ja guard and the one to 何 ([E4 BD] + [95]) is not.
        if (const char* e = std::getenv("STRATA_TEST_TOKEN_PIECES"); e != nullptr && *e != '\0') {
            std::string all = e;
            for (size_t at = 0; at <= all.size();) {
                const size_t end = std::min(all.find(';', at), all.size());
                const std::string item = all.substr(at, end - at);
                at = end + 1;
                if (item.empty()) continue;
                const size_t sep = item.rfind('@');
                check(sep != std::string::npos);
                const std::string path = item.substr(0, sep);
                const int vocab = std::atoi(item.c_str() + sep + 1);
                strata::core::GuardPieces R;
                check(strata::core::load_token_pieces(path, vocab, R, err));
                int32_t a0 = -1, x95 = -1;
                for (const int32_t id : R.cont) {
                    if (R.lead[(size_t) id] == lead({0xA0}, false)) a0 = id;
                    if (R.lead[(size_t) id] == lead({0x95}, false)) x95 = id;
                }
                check(a0 >= 0 && x95 >= 0 && R.cls[0x4F60] != 0xFF && (R.cls[0x4F60] & 1) == 0 && (R.cls[0x4F55] & 1) != 0);
                strata::core::piece_lowered(R, nullptr, vocab, ja, E4BD, low);
                check(std::find(low.begin(), low.end(), a0) != low.end() && std::find(low.begin(), low.end(), x95) == low.end());
                std::printf("logit_bias_test: %s: %d tokens, %zu start with a piece; after E4 BD a ja guard lowers %zu of them\n", path.c_str(),
                            vocab, R.cont.size(), low.size());
            }
        }
    }
    // ---- QuantLab (12/07) add_sampled_row_bias: the bias a row was sampled with, on the host (STRATA_QL_THINK_NO_EOS's replacement) ----
    {
        using strata::core::add_sampled_row_bias;
        // a row of 6 logits: token 2 is the raw argmax (the guard lowers it), 5 is a stop token, 3 the best other the guard keeps
        const std::vector<float> raw = {1.0f, 2.0f, 9.0f, 4.0f, 3.0f, 8.0f};
        const std::vector<float> guarded = {0, 0, -100.0f, 0, 0, 0}, own = {0, -1.0f, 0, 0, 0, 0}, word = {0, 0, -100.0f, -50.0f, 0, 0};
        const std::vector<float> none;
        auto pick = [&](std::vector<float> r) {   // think_gap_fix: the stop token out, then the most likely other
            r[5] = -INFINITY;
            return (int) (std::max_element(r.begin(), r.end()) - r.begin());
        };
        std::vector<float> r = raw;
        check(pick(r) == 2);   // the raw row: the guarded token (the bug of 12/07)
        add_sampled_row_bias(r.data(), 6, 0, guarded, own, 0u, none, 0u, nullptr, 0, 0.0f);
        check(pick(r) == 3 && r[2] == 9.0f - 100.0f && r[1] == 2.0f);   // the guarded array, not the released one
        r = raw;
        add_sampled_row_bias(r.data(), 6, 1, guarded, own, 0x2u, none, 0u, nullptr, 0, 0.0f);   // row 1 released: the request's own bias
        check(pick(r) == 2 && r[1] == 1.0f && r[2] == 9.0f);
        r = raw;
        add_sampled_row_bias(r.data(), 6, 1, guarded, none, 0x2u, none, 0u, nullptr, 0, 0.0f);   // released with no own bias: nothing
        check(r == raw);
        r = raw;
        add_sampled_row_bias(r.data(), 6, 2, guarded, own, 0x1u, word, 0x4u, nullptr, 0, 0.0f);   // the word guard's row: alt2
        check(pick(r) == 4 && r[3] == -46.0f);
        r = raw;
        add_sampled_row_bias(r.data(), 6, 2, guarded, own, 0x4u, word, 0x4u, nullptr, 0, 0.0f);   // released wins over alt2 (row_bias)
        check(r[1] == 1.0f && r[2] == 9.0f && r[3] == 4.0f);
        r = raw;
        add_sampled_row_bias(r.data(), 6, 2, guarded, own, 0u, none, 0x4u, nullptr, 0, 0.0f);   // alt2 rows without an alt2 array: the base
        check(r[2] == 9.0f - 100.0f && r[3] == 4.0f);
        r = raw;
        add_sampled_row_bias(r.data(), 6, 0, none, none, 0u, none, 0u, nullptr, 0, 0.0f);   // a request without any bias: the raw row, unchanged
        check(r == raw && pick(r) == 2);
        r = raw;
        add_sampled_row_bias(r.data(), 6, 0, std::vector<float>(5, -1.0f), none, 0u, none, 0u, nullptr, 0, 0.0f);   // another size: nothing
        check(r == raw);
        // the pieces of row 1 of a window (flat: row * vocab + id), each id once: 3 twice and 4 once; row 0's entry (id 2) is not row 1's
        const int32_t pidx[] = {1 * 6 + 3, 0 * 6 + 2, 1 * 6 + 3, 1 * 6 + 4};
        r = raw;
        add_sampled_row_bias(r.data(), 6, 1, none, none, 0u, none, 0u, pidx, 4, 100.0f);
        check(r[3] == 4.0f - 100.0f && r[4] == 3.0f - 100.0f && r[2] == 9.0f && pick(r) == 2);
        r = raw;
        add_sampled_row_bias(r.data(), 6, 1, guarded, none, 0u, none, 0u, pidx, 4, 100.0f);   // the array, then the pieces
        check(pick(r) == 1 && r[2] == -91.0f && r[3] == -96.0f);
        r = raw;
        add_sampled_row_bias(r.data(), 6, 32, guarded, none, 0u, none, 0u, nullptr, 0, 0.0f);   // past the 32 rows a window holds: nothing
        check(r == raw);
    }
    std::puts("logit_bias_test: passed, including 103215 bans and the script guard (and the word guard, its kept words too; the UTF-8 pieces; "
              "the sampled row's bias on the host)");
}
