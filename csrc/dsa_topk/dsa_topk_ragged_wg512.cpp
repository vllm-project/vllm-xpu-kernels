// Ragged top-k, 512-item work-groups (see dsa_topk_ragged_wg.h).
#define DSA_TOPK_BLOCK 512
#define DSA_TOPK_NS dsa_topk_wg512
#define DSA_TOPK_WG_ENTRY ragged_wg512
#include "dsa_topk/dsa_topk_ragged_wg.inc"
