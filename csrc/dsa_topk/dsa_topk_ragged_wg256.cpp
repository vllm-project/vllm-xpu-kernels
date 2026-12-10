// Ragged top-k, 256-item work-groups (see dsa_topk_ragged_wg.h).
#define DSA_TOPK_BLOCK 256
#define DSA_TOPK_NS dsa_topk_wg256
#define DSA_TOPK_WG_ENTRY ragged_wg256
#include "dsa_topk/dsa_topk_ragged_wg.inc"
