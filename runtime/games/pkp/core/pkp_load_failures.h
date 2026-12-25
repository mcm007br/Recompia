// SPDX-License-Identifier: GPL-3.0-or-later
// Game layer: names the resource the game failed to create (pkp_load_failures.cpp).
#pragma once
#include <string>
#include "core/pkp_feature.h"

namespace nxrt::games::pkp {
extern const Feature kLoadFailuresFeature;
// Current resource-manager state summary (never blocks, safe from any thread).
std::string load_failures_report();
}
