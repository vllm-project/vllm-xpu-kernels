// SPDX-License-Identifier: Apache-2.0
// Per-image load settings of the M=1 QSA fast path. Included first by decode.h.
#pragma once

// Device images of the fast path only (K3 = 6, Spec = 9; the long Spec image
// maps to 9). The GDN and multi-row kernels keep the original preload and
// out-projection depth.
#if defined(Q4_TU) && (Q4_TU == 6 || Q4_TU == 9)
  #define Q4_PRELOAD_PLAIN
  #define Q4_OUT_DEPTH 8
#endif
