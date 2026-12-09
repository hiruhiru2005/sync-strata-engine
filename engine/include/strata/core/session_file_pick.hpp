// QuantLab (12/09, engine 1): the choice behind session_deepest_checkpoint (conversation_file.hpp), apart from the
// environment so the tests can ask it both ways.  Its own header, not conversation_file.hpp: generate.cpp, which
// includes that one, then compiles to the same bytes as in the 0.2.0 engine (9b3b2c960).
#pragma once

#include "strata/core/conversation_cache.hpp"

#include <vector>

namespace strata::core {

// The deepest checkpoint of `chain` (nullptr for an empty chain; equal lengths: the first).  pin_first: with a pinned
// checkpoint in the chain, the deepest PINNED one instead (upstream's choice since pin=N).
const ConversationCheckpoint* session_deepest_checkpoint_pick(const std::vector<ConversationCheckpoint>& chain,
                                                              bool pin_first);

} // namespace strata::core
