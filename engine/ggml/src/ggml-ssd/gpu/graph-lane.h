// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "provider.h"

namespace ssd { namespace gpu {
// A GPU expert lane for any ggml backend whose device shares host memory and can read it in place. It serves grouped
// prefill on all such devices (and decode host-GPU execution on backends with zero-residency host imports, such as
// Metal), through the ordinary backend interface: a breadth-first graph of the chain (up, gate, the activation, down)
// over the layer's experts, reading weights in place from registered host memory. It holds no resident expert cache
// across layers; the host ledger prices the device's buffers as host memory when the device's memory is the host's
// (provider_v1::device_is_unified). The sink's cost table moves an expert here when the measured lines say so.
const provider_v1 * graph_lane_provider();
}} // namespace ssd::gpu
