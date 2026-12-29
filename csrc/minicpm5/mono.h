// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <sycl/ext/oneapi/experimental/clock.hpp>
#include <sycl/ext/oneapi/experimental/group_load_store.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/intel/experimental/cache_control_properties.hpp>

#include <cstdint>
#include <cmath>
#include <type_traits>

#include "minicpm5/dpas.h"
#include "minicpm5/arguments.h"

namespace vllm::minicpm5::mono {
constexpr int H = 2048, E = 160, Top = 16, D = 128;
constexpr int Groups = 32, Local = 512, Subgroups = Local / 16;
constexpr int MaxRows = 8, Phases = 16;
constexpr int Epoch = Phases * 16, Failed = Epoch + 1;
constexpr int FailureKind = Failed + 1, FailurePhase = Failed + 2;
constexpr int FailureCall = Failed + 3, FailureObserved = Failed + 4;
constexpr int PairEpochs = Epoch + 16 + MaxRows * 4;
constexpr int ControlWords = PairEpochs + MaxRows;
constexpr uint64_t WaitCycles = 1ull << 35;
constexpr size_t TaggedMailboxWords = MaxRows * (MaxRows + 1) * (H / 2);
constexpr int MailboxPairs = MaxRows * (H / Groups / 2);
constexpr int ReadyStride = 8;  // One cache line per WG.
constexpr size_t PacketWords = Groups * (MailboxPairs / 2 + ReadyStride);
constexpr size_t MailboxWords = TaggedMailboxWords + 4 * PacketWords;

using Weights = WeightPointers<scalar_t>;
using Workspace = WorkspacePointers<scalar_t>;
using Step = StepPointers<scalar_t>;

using Flag = sycl::atomic_ref<
    uint32_t,
    sycl::memory_order::relaxed,
    sycl::memory_scope::device,
    sycl::access::address_space::global_space>;
using Mail = sycl::atomic_ref<
    uint64_t,
    sycl::memory_order::relaxed,
    sycl::memory_scope::system,
    sycl::access::address_space::global_space>;

// The epoch and counters are the same device address for all active lanes
// in the subgroup. A scalar load keeps the global UC hint through JIT.
inline uint32_t poll_uncached(const uint32_t* pointer) {
#ifdef __SYCL_DEVICE_ONLY__
  uint32_t result;
  asm volatile(
      "{\n"
      ".decl address v_type=G type=uq num_elts=1 alias=<%1,0>\n"
      ".decl value v_type=G type=ud num_elts=16 alias=<%0,0>\n"
      ".decl payload v_type=G type=ud num_elts=1\n"
      "lsc_load.ugm.uc.ca (M1_NM, 1) payload:d32t flat[address]:a64\n"
      "mov (M1, 16) value(0,0)<1> payload(0,0)<0;1,0>\n"
      "}\n"
      : "=rw"(result)
      : "rw"(uint64_t(pointer))
      : "memory");
  return result;
#else
  return *pointer;
#endif
}

inline uint32_t epoch_load(const uint32_t* pointer) {
  return poll_uncached(pointer);
}

inline uint64_t clock_now() {
  return sycl::ext::oneapi::experimental::clock<
      sycl::ext::oneapi::experimental::clock_scope::sub_group>();
}

inline bool
advance_wait_clock(uint64_t now, uint64_t& previous, uint64_t& waited) {
  // The subgroup clock can move backwards. Preserve the elapsed budget
  // across that sample and add only forward progress.
  if (now >= previous) waited += now - previous;
  previous = now;
  return waited > WaitCycles;
}

inline void fail(
    uint32_t* control,
    uint32_t kind,
    uint32_t phase,
    uint32_t call,
    uint32_t observed,
    uint32_t* health = nullptr) {
  if (health) Flag(health[0]).store(1);
  uint32_t expected = 0;
  if (Flag(control[Failed]).compare_exchange_strong(expected, 1)) {
    Flag(control[FailureKind]).store(kind);
    Flag(control[FailurePhase]).store(phase);
    Flag(control[FailureCall]).store(call);
    Flag(control[FailureObserved]).store(observed);
  }
}

// Directly reused from the reference wg_bar: SLM-only synchronization does
// not wait for unrelated global preloads or invalidate the data cache.
inline void reference_wg_bar(sycl::group<1> group) {
#ifdef __SYCL_DEVICE_ONLY__
  __spirv_ControlBarrier(
      __spv::Scope::Workgroup,
      __spv::Scope::Workgroup,
      __spv::MemorySemanticsMask::AcquireRelease |
          __spv::MemorySemanticsMask::WorkgroupMemory);
#else
  sycl::group_barrier(group);
#endif
}

#include "minicpm5/reference_norm.h"

template <int LocalWriters = Local>
inline void grid_signal(
    sycl::nd_item<1> item,
    uint32_t* control,
    int phase,
    uint32_t call,
    uint32_t* health = nullptr) {
  // Every actual global writer releases before the leader publishes the WG.
  // Read-only lanes need not drain unrelated preloads at this handoff.
  static_assert(LocalWriters > 0 && LocalWriters <= Local);
  if constexpr (LocalWriters == Local) {
    sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
  } else if (item.get_local_linear_id() < LocalWriters) {
    sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
  }
  reference_wg_bar(item.get_group());
  if (item.get_local_linear_id() == 0)
    Flag(control[phase * 16]).fetch_add(1, sycl::memory_order::acq_rel);
}

template <int GlobalReaders = Groups * Local, bool LeaderAcquire = false>
inline bool grid_wait(
    sycl::nd_item<1> item,
    uint32_t* control,
    int phase,
    uint32_t call,
    uint32_t* health = nullptr) {
  // Match reference wait_for: one polling lane per WG, relaxed polls, and
  // health/clock checks only on the slow path. An acquire on every poll
  // invalidates L1 repeatedly and stalls the entire persistent grid.
  if (item.get_local_linear_id() == 0) {
    uint64_t previous = clock_now(), waited = 0;
    uint32_t polls = 0;
    while (int32_t(poll_uncached(control + phase * 16) - Groups * call) < 0) {
      if (++polls % 256 == 0 &&
          (Flag(control[Failed]).load() || (health && Flag(health[0]).load()) ||
           advance_wait_clock(clock_now(), previous, waited))) {
        fail(
            control,
            1,
            phase,
            call,
            poll_uncached(control + phase * 16),
            health);
        break;
      }
    }
  }
  static_assert(GlobalReaders >= 0 && GlobalReaders <= Groups * Local);
  if constexpr (LeaderAcquire) {
    // Counter release-sequence -> leader device acquire -> WG barrier.
    // The barrier covers global AND local memory, propagating the acquired
    // producer writes to all consumers; it is not the SLM-only wg_bar.
    if (item.get_local_linear_id() == 0)
      sycl::atomic_fence(
          sycl::memory_order::acquire, sycl::memory_scope::device);
    sycl::group_barrier(item.get_group(), sycl::memory_scope::work_group);
  } else {
    reference_wg_bar(item.get_group());
    static_assert(GlobalReaders >= 0 && GlobalReaders <= Groups * Local);
    // Reused global scratch requires a consumer acquire. The default covers
    // every work-item. Two callers prove a smaller payload-reader set: B1
    // rotary owners after QKV, and no payload readers after final completion.
    // Every WG leader still acquires before checking the shared health flags.
    if constexpr (GlobalReaders == Groups * Local) {
      sycl::atomic_fence(
          sycl::memory_order::acquire, sycl::memory_scope::device);
    } else if (
        item.get_local_linear_id() == 0 ||
        item.get_global_linear_id() < GlobalReaders) {
      sycl::atomic_fence(
          sycl::memory_order::acquire, sycl::memory_scope::device);
    }
  }
  // Every producer has completed before this point. Read the sticky health
  // once per work-group and broadcast it instead of issuing 512 RMW loads
  // and acquire invalidations against the same cache line.
  bool healthy = false;
  if (item.get_local_linear_id() == 0)
    healthy =
        Flag(control[Failed]).load(sycl::memory_order::relaxed) == 0 &&
        (!health || Flag(health[0]).load(sycl::memory_order::relaxed) == 0);
  return sycl::group_broadcast(item.get_group(), healthy, 0);
}

inline bool grid_barrier(
    sycl::nd_item<1> item,
    uint32_t* control,
    int phase,
    uint32_t call,
    uint32_t* health = nullptr) {
  grid_signal(item, control, phase, call, health);
  return grid_wait(item, control, phase, call, health);
}

template <int PairRows = 0>
inline void finish_layer(
    sycl::nd_item<1> item,
    const Step& step,
    uint32_t call,
    uint32_t pair_tag = 0) {
  constexpr int Completion = 11;
  sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
  reference_wg_bar(item.get_group());
  if (item.get_local_linear_id() != 0) return;
  const uint32_t previous = Flag(step.control[Completion * 16])
                                .fetch_add(1, sycl::memory_order::acq_rel);
  // The release sequence orders every WG's completed output or sticky
  // failure before the last arrival. No WG waits for another one to exit.
  if (previous + 1 != Groups * call || Flag(step.control[Failed]).load() ||
      (step.health && Flag(step.health[0]).load()))
    return;
  for (int phase = 0; phase < Phases; ++phase)
    if (phase != Completion) step.control[phase * 16] = Groups * call;
  if constexpr (PairRows > 0)
    step.control[PairEpochs + PairRows - 1] = pair_tag;
  Flag(step.control[Epoch]).store(call, sycl::memory_order::release);
}

template <bool LeaderAcquire>
inline bool grid_barrier_handoff(
    sycl::nd_item<1> item,
    uint32_t* control,
    int phase,
    uint32_t call,
    uint32_t* health = nullptr) {
  if constexpr (LeaderAcquire) {
    grid_signal(item, control, phase, call, health);
    return grid_wait<Groups * Local, true>(item, control, phase, call, health);
  } else {
    return grid_barrier(item, control, phase, call, health);
  }
}

inline bool row_metadata_valid(
    int length,
    int64_t position,
    int64_t slot,
    int block_size,
    int64_t cache_blocks,
    int64_t block_table_cols,
    int64_t rope_cache_rows) {
  if (slot == -1) return true;
  return slot >= 0 && block_size > 0 && cache_blocks > 0 &&
         slot / block_size < cache_blocks && length > 0 &&
         length <= MaxContext && position == int64_t(length) - 1 &&
         (position < 32768 || position < rope_cache_rows) &&
         (int64_t(length) + block_size - 1) / block_size <= block_table_cols;
}

inline void
rotary_pair(const Step& step, int r, int d, scalar_t& cs, scalar_t& sn) {
  const int64_t position = step.positions[r];
  if (position >= 32768 && step.slots[r] >= 0) {
    cs = step.rope_cache[position * D + d];
    sn = step.rope_cache[position * D + D / 2 + d];
  } else {
    // Preserve the qualified short-context rounding; long positions use
    // the model's canonical cache instead of an independent pow/trig path.
    const float angle = float(position) * sycl::pow(5000000.f, -2.f * d / D);
    cs = scalar_t(sycl::cos(angle));
    sn = scalar_t(sycl::sin(angle));
  }
}

// An IPC write can arrive as two dwords. Match the tag in both dwords
// before using either half of the payload.
inline uint64_t encode_mail(uint32_t payload, uint32_t tag) {
  return (uint64_t(tag) << 48) | (uint64_t(payload >> 16) << 32) |
         (uint64_t(tag) << 16) | uint16_t(payload);
}

inline bool mail_matches(uint64_t value, uint32_t tag) {
  return uint16_t(value >> 48) == tag && uint16_t(value >> 16) == tag;
}

inline uint32_t mail_payload(uint64_t value) {
  return uint32_t(uint16_t(value)) | (uint32_t(uint16_t(value >> 32)) << 16);
}

inline uint32_t next_pair_tag(uint32_t previous) {
  return previous == 0xffffu ? 1u : previous + 1u;
}

template <int Rows>
inline uint32_t read_pair_tag(const Step& step) {
  return next_pair_tag(poll_uncached(step.control + PairEpochs + Rows - 1));
}

inline bool receive_payload_slow(
    uint64_t* pointer,
    uint32_t tag,
    uint32_t* control,
    uint32_t offset,
    uint32_t& payload,
    uint32_t* health = nullptr) {
  uint64_t previous = clock_now(), waited = 0;
  uint64_t value;
  uint32_t polls = 0;
  do {
    value = Mail(*pointer).load();
    if (++polls % 256 == 0 &&
        (Flag(control[Failed]).load() || (health && Flag(health[0]).load()) ||
         advance_wait_clock(clock_now(), previous, waited))) {
      fail(control, 2, offset, tag, uint32_t(value >> 48), health);
      return false;
    }
  } while (!mail_matches(value, tag));
  payload = mail_payload(value);
  return true;
}

inline bool receive_payload(
    uint64_t* pointer,
    uint32_t tag,
    uint32_t* control,
    uint32_t offset,
    uint32_t& payload,
    uint32_t* health = nullptr) {
  const uint64_t value = Mail(*pointer).load();
  if (!mail_matches(value, tag))
    return receive_payload_slow(pointer, tag, control, offset, payload, health);
  payload = mail_payload(value);
  return true;
}

// Reference ar_two transport: both local partials have already been rounded
// to BF16, so two values fit losslessly in one tagged mailbox word.
template <int TP, int Rows>
inline bool reduce_pair(
    float& first,
    float& second,
    int phase,
    int row,
    int col,
    uint32_t tag,
    const Step& step) {
  if constexpr (TP == 1) return true;
  // Each width advances only its own tag and writes every word in its
  // bank. When the tag wraps, no dormant width retains the next tag.
  constexpr size_t Base = Rows * (Rows - 1) * (H / 2);
  const size_t offset = Base + (phase * Rows + row) * (H / 2) + col / 2;
  const uint32_t payload = pack16(scalar_t(first), scalar_t(second));
  Mail(step.peer[offset]).store(encode_mail(payload, tag));
  uint32_t peer;
  if (!receive_payload(
          step.mailbox + offset, tag, step.control, offset, peer, step.health))
    return false;
  first += float(sycl::bit_cast<scalar_t>(uint16_t(peer)));
  second += float(sycl::bit_cast<scalar_t>(uint16_t(peer >> 16)));
  return true;
}

// One BF16 pair per work-item is one dword in a contiguous WG message.
// Double buffering prevents an early peer from overwriting an unread packet.
template <int Rows>
inline bool reduce_packet(
    sycl::nd_item<1> item,
    float& first,
    float& second,
    int phase,
    uint32_t call,
    const Step& step) {
  static_assert(Rows > 0 && Rows <= MaxRows);
  constexpr int Pairs = Rows * (H / Groups / 2);
  const int lid = item.get_local_linear_id();
  const int wg = item.get_group_linear_id();
  const size_t base =
      TaggedMailboxWords + (phase * 2 + (call & 1u)) * PacketWords;
  const size_t ready = base + Groups * MailboxPairs / 2 + wg * ReadyStride;
  const size_t index = wg * MailboxPairs + lid;
  if (lid < Pairs) {
    auto* destination = reinterpret_cast<volatile uint32_t*>(step.peer + base);
    destination[index] = pack16(scalar_t(first), scalar_t(second));
  }
  item.barrier(sycl::access::fence_space::global_and_local);
  bool ok = false;
  if (lid == 0) {
#ifdef __SYCL_DEVICE_ONLY__
    asm volatile("lsc_fence.ugm.clean.sysrel" ::: "memory");
#endif
    sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
    const uint64_t tag = (uint64_t(1) << 32) | call;
    Mail(step.peer[ready]).store(tag);
    uint64_t previous = clock_now(), waited = 0;
    uint32_t polls = 0;
    uint64_t incoming;
    while ((incoming = Mail(step.mailbox[ready]).load()) != tag) {
      if (++polls % 256 == 0 &&
          (Flag(step.control[Failed]).load() ||
           (step.health && Flag(step.health[0]).load()) ||
           advance_wait_clock(clock_now(), previous, waited))) {
        fail(step.control, 2, phase, call, uint32_t(incoming), step.health);
        break;
      }
    }
    ok = incoming == tag;
#ifdef __SYCL_DEVICE_ONLY__
    asm volatile("lsc_fence.ugm.invalidate.sysacq" ::: "memory");
#endif
    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
  }
  item.barrier(sycl::access::fence_space::global_and_local);
  if (!sycl::group_broadcast(item.get_group(), ok, 0)) return false;
  if (lid < Pairs) {
    const auto* source = reinterpret_cast<const uint32_t*>(step.mailbox + base);
    const uint32_t peer = source[index];
    first += float(sycl::bit_cast<scalar_t>(uint16_t(peer)));
    second += float(sycl::bit_cast<scalar_t>(uint16_t(peer >> 16)));
  }
  return true;
}

#include "minicpm5/reference_projection.h"
#include "minicpm5/reference_attention.h"
#include "minicpm5/reference_router.h"
#include "minicpm5/reference_moe.h"

// DPAS QK uses the eight GQA queries as matrix rows. The FP32 online softmax
// and PV accumulation reuse each loaded value vector across those queries.
template <int TP, int Rows, bool Dense>
class Layer;
template <int TP, int Rows, bool Dense>
class PaddedLayer;
template <int TP, int Rows, bool Dense>
class TiledQkvLayer;
template <int TP, int Rows, bool FixedPages>
class BatchedVerifyLayer;
template <int TP, int Rows, bool FixedPages>
class BatchedPreOLayer;
template <int Rows>
class BatchedTailLayer;

enum class LayerInput { Full, GatedAttention, PostAttentionNorm };

template <
    int TP,
    int Rows,
    bool Dense,
    bool IgnorePadding = false,
    bool TiledQkv = false,
    bool FastVerify = false,
    bool FixedVerifyPages = false,
    LayerInput Input = LayerInput::Full>
void launch(sycl::queue& queue, Weights weights, Workspace work, Step step) {
  static_assert(!IgnorePadding || ((Rows == 4 || Rows == 8) && !Dense));
  constexpr int Q = 32 / TP, KV = 2 / TP, QDim = Q * D;
  constexpr int QKV = 2 * QDim + 2 * KV * D;
  constexpr int I = 512 / TP, DenseI = 8192 / TP;
  // Router partials reuse the dead attention buffer, including in the
  // smaller non-reference-attention allocation accepted by the host ABI.
  static_assert(Groups * Rows * E <= MaxRows * Groups * Q * (D + 2));
  constexpr int IS = DenseI > (Top + 1) * I ? DenseI : (Top + 1) * I;
  constexpr bool LocalSharedActivation = !Dense;
  static_assert(!FastVerify || (Rows == 8 && IgnorePadding));
  constexpr bool VerifyBatch = FastVerify;
  constexpr bool FromPreO = Input == LayerInput::GatedAttention;
  constexpr bool TailOnly = Input == LayerInput::PostAttentionNorm;
  // One work-group publishes each row's Top16 for shared verify and the
  // four-row attention split.
  constexpr bool RowRouter = TailOnly || VerifyBatch || (FromPreO && Rows == 4);
  constexpr bool AlternateGuPartial = FromPreO && Rows == 8;
  constexpr int AdditionalGuPartial = AlternateGuPartial ? Rows * H : 0;
  static_assert(!FixedVerifyPages || VerifyBatch);
  static_assert(
      !TailOnly ||
      (TP == 1 && !Dense && IgnorePadding &&
       ((Rows == 4 && !VerifyBatch) || (Rows == 8 && FixedVerifyPages))));
  static_assert(
      !FromPreO || (TP == 2 && !Dense &&
                    (Rows == 1 || (Rows == 8 && FixedVerifyPages) ||
                     (Rows == 4 && IgnorePadding))));
  constexpr bool InlineKV = Rows == 1 || VerifyBatch;
  constexpr bool B1Tail = TP == 2 && Rows == 1;
  constexpr bool B1Prt = B1Tail && !Dense;
  static_assert(!TiledQkv || Rows == 1);

  constexpr bool BatchedPrPreload = Rows == 8 || (TP == 2 && Rows == 4);
  constexpr bool BatchedQkvPreload = BatchedPrPreload;
  constexpr int BatchedProjectionChunks = Rows == 8 ? 8 : 16;
  constexpr int OutputProjectionChunks =
      Rows == 8 ? QDim / 256 : BatchedProjectionChunks;
  static_assert(!B1Prt || Groups * (E + 512) <= MaxRows * Groups * Q * (D + 2));
  constexpr int QkvTilesPerGroup = (QKV / 16 + Groups - 1) / Groups;
  constexpr int QkvSlices = TiledQkv && TP == 2 ? TiledQkvSlices : 8;
  constexpr int CanonicalQkvExtra =
      Rows == 1 && (TP == 2 || TiledQkv)
          ? QkvTilesPerGroup * QkvSlices * 16 * 2 - H
          : 0;
  queue.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<scalar_t, 1> normed(
        Rows * H + CanonicalQkvExtra + AdditionalGuPartial, cgh);
    // Reuse norm scalars for the B1 rotary table, then the chunk plan.
    constexpr int NormWords = Rows == 1 ? D + 4 : Rows * (Subgroups + 1) + 3;
    sycl::local_accessor<float, 1> norms(NormWords, cgh);
    constexpr int QWords = Rows * KV * 2 * (D / 16) * 16 * 4;
    constexpr int MergeWords =
        Rows * AttentionChunks<TP, Rows>::Slots + Rows +
        (Rows == 1 ? AttentionChunks<TP, Rows>::Slots + Subgroups + 1 : 0);
    constexpr int AttentionWords = QWords > MergeWords ? QWords : MergeWords;
    constexpr int PackedWords = QDim / 16 * Rows * 8;
    // B1 routed down reduces two partitions for every expert in this SLM.
    constexpr int DownWords = Rows == 1 && !Dense ? Subgroups * 64 : 0;
    // Wide gate/up keeps four output tiles per subgroup for every row.
    constexpr int GateUpWords =
        !Dense && Rows <= 2 ? Subgroups * 4 * Rows * 16 : 0;
    constexpr int MoeWords = DownWords > GateUpWords ? DownWords : GateUpWords;
    constexpr int ProjectionWords =
        PackedWords > MoeWords ? PackedWords : MoeWords;
    constexpr int StandardWords =
        AttentionWords > ProjectionWords ? AttentionWords : ProjectionWords;
    constexpr int KvStagingWords =
        FixedVerifyPages && TP == 1 && Rows == 8 ? 4 * SharedKvTileWords : 0;
    constexpr int TemporaryWords =
        StandardWords > KvStagingWords ? StandardWords : KvStagingWords;
    sycl::local_accessor<UInt4, 1> attention_slm(
        (TemporaryWords + Subgroups + 3) / 4, cgh);
    sycl::local_accessor<int, 1> selected(Rows * Top, cgh);
    sycl::local_accessor<int, 1> union_experts(Rows * Top, cgh);
    sycl::local_accessor<int, 1> union_choices(Rows * Top * Rows, cgh);
    sycl::local_accessor<int, 1> union_count(1, cgh);
    sycl::ext::oneapi::experimental::properties properties{
        sycl::ext::intel::experimental::grf_size<256>};
    using BaseKernel = std::conditional_t<
        TiledQkv,
        TiledQkvLayer<TP, Rows, Dense>,
        std::conditional_t<
            IgnorePadding,
            PaddedLayer<TP, Rows, Dense>,
            Layer<TP, Rows, Dense>>>;
    using StandardKernel = std::conditional_t<
        VerifyBatch,
        BatchedVerifyLayer<TP, Rows, FixedVerifyPages>,
        BaseKernel>;
    using PreOKernel = std::conditional_t<
        FromPreO,
        BatchedPreOLayer<TP, Rows, FixedVerifyPages>,
        StandardKernel>;
    using Kernel =
        std::conditional_t<TailOnly, BatchedTailLayer<Rows>, PreOKernel>;
    cgh.parallel_for<Kernel>(
        sycl::nd_range<1>(Groups * Local, Local),
        properties,
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
          const int lid = item.get_local_linear_id();
          const int wg = item.get_group_linear_id();
          const int global = wg * Local + lid;
          auto sg = item.get_sub_group();
          const int lane = sg.get_local_linear_id();
          // Spread even a short DPAS tile range over all resident groups.
          // Group-major IDs put the 128 output-projection tiles on only four
          // of the 32 groups, leaving the other Xe cores waiting at the grid
          // hand-off. Subgroup-major IDs retain unique ownership and the same
          // per-output accumulation order.
          const int sid = sg.get_group_linear_id() * Groups + wg;
          float routed[2];
          const uint32_t call = epoch_load(step.control + Epoch) + 1u;
          constexpr int PairRows = TP == 2 && !VerifyBatch ? Rows : 0;
          uint32_t pair_tag = 0;
          if constexpr (PairRows > 0)
            if (lid < Rows * (H / Groups / 2))
              pair_tag = read_pair_tag<Rows>(step);
          const auto* x =
              TailOnly
                  ? step.hidden
                  : normed.template get_multi_ptr<sycl::access::decorated::no>()
                        .get();
          auto* reference_storage = reinterpret_cast<uint32_t*>(
              attention_slm
                  .template get_multi_ptr<sycl::access::decorated::no>()
                  .get());
          auto* reduction_storage = reinterpret_cast<float*>(
              normed.template get_multi_ptr<sycl::access::decorated::no>()
                  .get());
          sycl::uint4 batched_output_raw
              [(B1Tail || BatchedPrPreload) ? OutputProjectionChunks : 1];
          if constexpr (FromPreO || TailOnly) {
            // The preceding Graph nodes have published the activation.
            // Slots only provide a padding mask for these split inputs.
            if (global < Rows && step.slots[global] < -1)
              fail(
                  step.control, 3, TailOnly ? 6 : 5, call, global, step.health);
          } else {
            for (int r = global; r < Rows; r += Groups * Local) {
              const int64_t slot = step.slots[r];
              const int length = step.lengths[r];
              if (!row_metadata_valid(
                      length,
                      step.positions[r],
                      slot,
                      step.block_size,
                      step.cache_blocks,
                      step.block_table_cols,
                      step.rope_cache_rows)) {
                fail(step.control, 3, 12, call, global, step.health);
                continue;
              }
              if (slot < 0) continue;
              const int current = step.blocks
                                      [r * step.block_table_stride +
                                       (length - 1) / step.block_size];
              if (slot != int64_t(current) * step.block_size +
                              (length - 1) % step.block_size)
                fail(step.control, 3, 12, call, global, step.health);
              for (int other = 0; other < r; ++other)
                if (step.slots[other] == slot)
                  fail(step.control, 3, 12, call, global, step.health);
            }
            // Page entries are independent. Keep row/slot checks above, and
            // distribute the table scan instead of serializing it on each row.
            const bool shared_pages =
                VerifyBatch && step.block_table_stride == 0;
            for (int r = 0; r < (shared_pages ? 1 : Rows); ++r) {
              int length = step.lengths[r];
              if (shared_pages) {
                // Row validation has its own checks above. Bound this read
                // even while another work-group is reporting a bad row.
                length = 0;
#pragma unroll
                for (int i = 0; i < Rows; ++i)
                  if (step.slots[i] >= 0)
                    length = sycl::max(length, step.lengths[i]);
              } else if (
                  step.slots[r] < 0 || !row_metadata_valid(
                                           length,
                                           step.positions[r],
                                           step.slots[r],
                                           step.block_size,
                                           step.cache_blocks,
                                           step.block_table_cols,
                                           step.rope_cache_rows)) {
                continue;
              }
              const int pages =
                  shared_pages
                      ? int(sycl::min(
                            (int64_t(length) + step.block_size - 1) /
                                step.block_size,
                            step.block_table_cols))
                      : (length + step.block_size - 1) / step.block_size;
              for (int b = global; b < pages; b += Groups * Local) {
                const int block = step.blocks[r * step.block_table_stride + b];
                if (block < 0 || block >= step.cache_blocks)
                  fail(step.control, 3, 12, call, global, step.health);
              }
            }
            if (!grid_barrier_handoff<true>(
                    item, step.control, 12, call, step.health))
              return;
            if (wg == 0 && lid < Rows * KV * 2)
              Flag(step.control[Epoch + 16 + lid]).store(0);
            sycl::uint4 batched_qkv_raw
                [BatchedQkvPreload ? BatchedProjectionChunks : 1];
            if constexpr (BatchedQkvPreload)
              reference_batched_projection_preload(
                  item, weights.qkv, batched_qkv_raw);
            reference_norm<Rows, true, TP == 2>(
                item,
                step.hidden,
                step.residual,
                step.slots,
                weights.input_norm,
                normed.template get_multi_ptr<sycl::access::decorated::no>()
                    .get(),
                norms.template get_multi_ptr<sycl::access::decorated::no>()
                    .get());
            reference_wg_bar(item.get_group());
            {
              {
                reference_projection_nk<
                    Rows,
                    H,
                    QKV,
                    H,
                    -1,
                    false,
                    BatchedQkvPreload,
                    BatchedQkvPreload,
                    Rows == 1 && (TP == 2 || TiledQkv),
                    TiledQkv>(
                    item,
                    weights.qkv,
                    x,
                    H,
                    work.qkv,
                    QKV,
                    weights.qkv_scale[0],
                    reference_storage,
                    reduction_storage,
                    nullptr,
                    0,
                    nullptr,
                    batched_qkv_raw);
              }
              if constexpr (Rows == 1) {
                grid_signal(item, step.control, 0, call, step.health);
                // Only rotary owners need this WG-local table. Its construction
                // does not consume QKV and can overlap the global hand-off.
                if (wg * Local < (Q + KV) * (D / 2) && lid < D / 2) {
                  scalar_t cs, sn;
                  rotary_pair(step, 0, lid, cs, sn);
                  norms[lid] = float(cs);
                  norms[D / 2 + lid] = float(sn);
                }
                if (!grid_wait<(Q + KV) * (D / 2), true>(
                        item, step.control, 0, call, step.health))
                  return;
              } else {
                if (!grid_barrier_handoff<true>(
                        item, step.control, 0, call, step.health))
                  return;
              }

              // One thread owns both halves of a NeoX rotary pair.
              for (int pair = global; pair < Rows * (Q + KV) * (D / 2);
                   pair += Groups * Local) {
                const int r = pair / ((Q + KV) * (D / 2));
                const int h = pair / (D / 2) % (Q + KV), d = pair % (D / 2);
                const int base =
                    r * QKV + (h < Q ? h * 2 * D : 2 * QDim + (h - Q) * D);
                scalar_t cs, sn;
                if constexpr (Rows == 1) {
                  cs = scalar_t(norms[d]);
                  sn = scalar_t(norms[D / 2 + d]);
                } else {
                  rotary_pair(step, r, d, cs, sn);
                }
                const float a = float(work.qkv[base + d]);
                const float b = float(work.qkv[base + d + D / 2]);
                const scalar_t first = scalar_t(a * float(cs) - b * float(sn));
                const scalar_t second = scalar_t(b * float(cs) + a * float(sn));
                work.qkv[base + d] = first;
                work.qkv[base + d + D / 2] = second;
                if constexpr (InlineKV) {
                  // The K-pair owner also owns these cache elements. V is ready
                  // from phase0; no cross-WG rotary-to-cache wait is needed.
                  const int64_t slot = step.slots[r];
                  if (h >= Q && slot >= 0) {
                    const int kvh = h - Q;
                    const int64_t offset =
                        (slot / step.block_size) * step.cache_block_stride +
                        kvh * step.cache_head_stride +
                        (slot % step.block_size) * step.cache_token_stride;
                    step.cache[offset + d] = first;
                    step.cache[offset + d + D / 2] = second;
                    const int value = r * QKV + 2 * QDim + KV * D + kvh * D + d;
                    step.cache[offset + D + d] = work.qkv[value];
                    step.cache[offset + D + d + D / 2] =
                        work.qkv[value + D / 2];
                  }
                }
              }
              if constexpr (!InlineKV) {
                if (!grid_barrier_handoff<true>(
                        item, step.control, 1, call, step.health))
                  return;
                for (int v = global; v < Rows * KV * D; v += Groups * Local) {
                  const int r = v / (KV * D), h = v / D % KV, d = v % D;
                  const int64_t slot = step.slots[r];
                  if (slot < 0) continue;
                  const int64_t offset =
                      (slot / step.block_size) * step.cache_block_stride +
                      h * step.cache_head_stride +
                      (slot % step.block_size) * step.cache_token_stride;
                  step.cache[offset + d] =
                      work.qkv[r * QKV + 2 * QDim + h * D + d];
                  step.cache[offset + D + d] =
                      work.qkv[r * QKV + 2 * QDim + KV * D + h * D + d];
                }
              }
              if (!grid_barrier_handoff<true>(
                      item, step.control, 2, call, step.health))
                return;

              auto* chunk_plan = reinterpret_cast<int*>(
                  norms.template get_multi_ptr<sycl::access::decorated::no>()
                      .get());
              reference_attention<TP, Rows, true, FixedVerifyPages>(
                  item, work, step, reference_storage, chunk_plan);
              if constexpr (B1Tail || (BatchedPrPreload)) {
                // PR signal -> full O preload -> wait -> attention merge.
                grid_signal(item, step.control, 3, call, step.health);
                reference_batched_projection_preload<
                    OutputProjectionChunks,
                    QDim>(item, weights.out, batched_output_raw);
                if (!grid_wait<Groups * Local, true>(
                        item, step.control, 3, call, step.health))
                  return;
              } else if (!grid_barrier_handoff<true>(
                             item, step.control, 3, call, step.health)) {
                return;
              }
              reference_attention_merge<TP, Rows>(
                  item,
                  work,
                  step,
                  reinterpret_cast<float*>(reference_storage),
                  chunk_plan);
            }
            // Output weights are independent of the attention merge. Load them
            // after publishing this WG, before waiting for the other producers.
            grid_signal(item, step.control, 4, call, step.health);
          }
          sycl::uint4 b1_router_raw[B1Prt ? 4 : 1],
              b1_shared_raw[B1Prt ? 4 : 1];
          UInt8 router_first[2];
          if constexpr (TailOnly) {
            reference_router_preload<Rows>(item, weights, router_first);
          } else {
            {
              const auto* attention = FromPreO ? step.hidden : work.attention;
              if constexpr (B1Prt) {
                reference_b1_router_preload(item, weights, b1_router_raw);
                reference_b1_shared_preload(item, weights, b1_shared_raw);
              }
              if constexpr (FromPreO && (B1Tail || BatchedPrPreload)) {
                // Weight prefetch precedes input packing and the optional wait.
                reference_batched_projection_preload<
                    OutputProjectionChunks,
                    QDim>(item, weights.out, batched_output_raw);
              }
              {
                if (!reference_projection_nk < Rows,
                    QDim,
                    H,
                    QDim,
                    FromPreO ? -1 : 4,
                    false,
                    B1Tail || BatchedPrPreload,
                    B1Tail || BatchedPrPreload > (item,
                                                  weights.out,
                                                  attention,
                                                  QDim,
                                                  step.res_out,
                                                  H,
                                                  weights.out_scale[0],
                                                  reference_storage,
                                                  reduction_storage,
                                                  step.control,
                                                  call,
                                                  step.health,
                                                  batched_output_raw))
                  return;
              }
              // Pair consumers read columns produced by other work-items. The
              // reference assigns all 64 columns to this WG; fallback
              // projections scatter ownership across WGs and still require a
              // grid hand-off.
              {
                sycl::group_barrier(item.get_group());
              }
            }
            // The reference projection assigns this WG its contiguous 64
            // columns. Each producer exchanges them directly with its peer WG.
            if constexpr (VerifyBatch && TP == 2) {
              const int r = lid / (H / Groups / 2);
              const int col = wg * (H / Groups) + 2 * (lid % (H / Groups / 2));
              const int n = r * H + col;
              float first = 0.f, second = 0.f;
              if (lid < MailboxPairs) {
                const auto* projection = step.res_out;
                first = float(projection[n]);
                second = float(projection[n + 1]);
              }
              if (!reduce_packet<Rows>(item, first, second, 0, call, step))
                return;
              if (lid < MailboxPairs) {
                const float values[2] = {first, second};
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                  const float residual =
                      FromPreO
                          ? float(step.residual[n + j])
                          : float(scalar_t(
                                float(step.hidden[n + j]) +
                                (step.residual ? float(step.residual[n + j])
                                               : 0.f)));
                  step.res_out[n + j] =
                      scalar_t(float(scalar_t(values[j])) + residual);
                }
              }
            } else if (lid < Rows * (H / Groups / 2)) {
              const int r = lid / (H / Groups / 2);
              const int col = wg * (H / Groups) + 2 * (lid % (H / Groups / 2));
              const int n = r * H + col;
              float first = float(step.res_out[n]);
              float second = float(step.res_out[n + 1]);
              if (reduce_pair<TP, Rows>(
                      first, second, 0, r, col, pair_tag, step)) {
                const float values[2] = {first, second};
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                  const float residual =
                      FromPreO
                          ? float(step.residual[n + j])
                          : float(scalar_t(
                                float(step.hidden[n + j]) +
                                (step.residual ? float(step.residual[n + j])
                                               : 0.f)));
                  step.res_out[n + j] =
                      scalar_t(float(scalar_t(values[j])) + residual);
                }
              }
            }
            if constexpr (B1Tail)
              grid_signal<H / Groups / 2>(
                  item, step.control, 5, call, step.health);
            else
              grid_signal(item, step.control, 5, call, step.health);
            if constexpr (!Dense && !B1Prt)
              reference_router_preload<Rows>(item, weights, router_first);
            if (!grid_wait<Groups * Local, true>(
                    item, step.control, 5, call, step.health))
              return;
            reference_norm<Rows, false, TP == 2>(
                item,
                step.res_out,
                nullptr,
                step.slots,
                weights.post_norm,
                normed.template get_multi_ptr<sycl::access::decorated::no>()
                    .get(),
                norms.template get_multi_ptr<sycl::access::decorated::no>()
                    .get());
            reference_wg_bar(item.get_group());
            for (int r = 0; r < Rows; ++r)
              for (int n = wg * (H / Groups) + lid; n < (wg + 1) * (H / Groups);
                   n += Local)
                work.normed[r * H + n] = normed[r * H + n];
            reference_wg_bar(item.get_group());
          }
          if constexpr (!Dense) {
            {
              if constexpr (B1Prt)
                reference_b1_router_partial(item, work, x, b1_router_raw);
              else
                reference_router_partial<Rows>(
                    item, weights, work, x, reference_storage, router_first);
            }
          }
          constexpr int SharedI = Dense ? DenseI : I;
          const uint8_t* shared = Dense ? weights.w13 : weights.shared13;
          const float scale =
              Dense ? weights.w13_scale[0] : weights.shared13_scale[0];
          const auto shared_gateup = [&]() {
            reference_shared_gateup<Rows, SharedI>(
                item,
                shared,
                x,
                H,
                work.intermediate + Top * I,
                IS,
                scale,
                reference_storage,
                reduction_storage);
          };
          if constexpr (B1Prt) {
            reference_b1_shared_partial(
                item, work, x, b1_shared_raw, reference_storage);
          } else if constexpr (LocalSharedActivation) {
            if constexpr (!FixedVerifyPages) shared_gateup();
          } else {
            reference_projection_nk<Rows, H, 2 * SharedI>(
                item,
                shared,
                x,
                H,
                work.expert_out,
                (Top + 1) * H,
                scale,
                reference_storage,
                reduction_storage);
          }
          if (!grid_barrier_handoff<true>(
                  item, step.control, 6, call, step.health))
            return;
          if constexpr (B1Prt) reference_b1_shared_finish(item, weights, work);
          if constexpr (!Dense) {
            if (!reference_router_finish < Rows,
                TP == 2 && Rows == 1,
                RowRouter > (item,
                             weights,
                             work,
                             step,
                             call,
                             reinterpret_cast<float*>(reference_storage)))
              return;
          }
          if constexpr (!LocalSharedActivation) {
            for (int v = global; v < Rows * SharedI; v += Groups * Local) {
              const int r = v / SharedI, n = v % SharedI;
              const float g = float(work.expert_out[r * (Top + 1) * H + n]);
              const float u =
                  float(work.expert_out[r * (Top + 1) * H + SharedI + n]);
              work.intermediate[r * IS + (Dense ? 0 : Top * I) + n] =
                  scalar_t(g / (1.f + sycl::exp(-g)) * u);
            }
            if (!grid_barrier_handoff<true>(
                    item, step.control, 14, call, step.health))
              return;
          }
          if constexpr (!Dense) {
            bool selection_ok = true;
            auto* local_selected =
                selected.template get_multi_ptr<sycl::access::decorated::no>()
                    .get();
            auto* local_routing =
                norms.template get_multi_ptr<sycl::access::decorated::no>()
                    .get();
            static_assert(NormWords >= Rows * Top);
            if constexpr (RowRouter) {
              static_assert(TemporaryWords >= Rows * E + 4 * RouterSortSize);
              if (wg < Rows)
                reference_router_select_row(
                    item,
                    weights,
                    work,
                    step,
                    call,
                    reinterpret_cast<float*>(reference_storage) + wg * E,
                    reinterpret_cast<uint64_t*>(reference_storage + Rows * E));
            } else if (
                sg.get_group_linear_id() < Rows &&
                step.slots[sg.get_group_linear_id()] >= 0) {
              const int r = sg.get_group_linear_id();
              {
                const auto* scores =
                    reinterpret_cast<const float*>(reference_storage);
                float selection[10];
#pragma unroll
                for (int j = 0; j < 10; ++j)
                  selection[j] = scores[r * E + lane * 10 + j] +
                                 weights.bias[lane * 10 + j];
                float total = 0.f;
                for (int k = 0; k < Top; ++k) {
                  float best = -INFINITY;
                  int index = E;
#pragma unroll
                  for (int j = 0; j < 10; ++j)
                    if (selection[j] > best) {
                      best = selection[j];
                      index = lane * 10 + j;
                    }
                  const float value =
                      sycl::reduce_over_group(sg, best, sycl::maximum<float>());
                  const int chosen = sycl::reduce_over_group(
                      sg, best == value ? index : E, sycl::minimum<int>());
                  if (chosen >= E) {
                    fail(step.control, 4, 7, call, global, step.health);
                    selection_ok = false;
                    break;
                  }
#pragma unroll
                  for (int j = 0; j < 10; ++j)
                    if (lane * 10 + j == chosen) selection[j] = -INFINITY;
                  const float unbiased = scores[r * E + chosen];
                  total += unbiased;
                  if (lane == 0) {
                    if constexpr (!VerifyBatch) {
                      local_selected[r * Top + k] = chosen;
                      local_routing[r * Top + k] = unbiased;
                    } else {
                      work.experts[r * Top + k] = chosen;
                      work.routing[r * Top + k] = unbiased;
                    }
                  }
                }
                if (!(total > 0.f) || !sycl::isfinite(total)) {
                  selection_ok = false;
                  fail(step.control, 4, 7, call, global, step.health);
                }
                if (lane == 0 && total > 0.f)
                  for (int k = 0; k < Top; ++k) {
                    if constexpr (!VerifyBatch) {
                      local_routing[r * Top + k] *= 3.66f / total;
                      if (wg == 0) {
                        work.experts[r * Top + k] = local_selected[r * Top + k];
                        work.routing[r * Top + k] = local_routing[r * Top + k];
                      }
                    } else
                      work.routing[r * Top + k] *= 3.66f / total;
                  }
              }
            }
            if constexpr (!RowRouter) {
              if (!sycl::all_of_group(item.get_group(), selection_ok)) return;
            } else if constexpr (FixedVerifyPages) {
              static_assert(LocalSharedActivation);
              // Routing and shared activation have independent outputs.
              // Publish Top16 first so other WGs can start expert gate/up.
              // Phase 9 publishes both activation paths before down.
              grid_signal(item, step.control, 7, call, step.health);
              shared_gateup();
              if (!grid_wait<Groups * Local, true>(
                      item, step.control, 7, call, step.health))
                return;
            } else {
              if (!grid_barrier_handoff<true>(
                      item, step.control, 7, call, step.health))
                return;
            }
            if constexpr (RowRouter) {
              if (lid < Rows * Top) {
                local_selected[lid] = work.experts[lid];
                local_routing[lid] = work.routing[lid];
              }
              reference_wg_bar(item.get_group());
            }
            {
              const auto local_selected =
                  selected.template get_multi_ptr<sycl::access::decorated::no>()
                      .get();
              const auto local_experts =
                  union_experts
                      .template get_multi_ptr<sycl::access::decorated::no>()
                      .get();
              const auto local_choices =
                  union_choices
                      .template get_multi_ptr<sycl::access::decorated::no>()
                      .get();
              const auto local_count =
                  union_count
                      .template get_multi_ptr<sycl::access::decorated::no>()
                      .get();
              if constexpr ((VerifyBatch && Rows == 8) || Rows == 4) {
                static_assert(TemporaryWords >= Rows * E + E / 16);
                // Ordinary selection reads router scores from this SLM.
                if constexpr (!RowRouter) reference_wg_bar(item.get_group());
                reference_expert_union_indexed<Rows, true>(
                    item,
                    local_selected,
                    local_experts,
                    local_choices,
                    local_count,
                    step.slots,
                    reinterpret_cast<int*>(reference_storage));
              } else {
                reference_expert_union<Rows, true, true>(
                    item,
                    work,
                    local_selected,
                    local_experts,
                    local_choices,
                    local_count,
                    step.slots);
              }
              if constexpr (WideMoeGateUp<TP, Rows>) {
                constexpr int GateUpColumns = TailOnly && Rows == 8 ? 32 : 64;
                static_assert(
                    TemporaryWords >= Subgroups * Rows * GateUpColumns);
                reference_moe_gateup_wide<TP, Rows, GateUpColumns>(
                    item,
                    weights,
                    work,
                    TailOnly ? x : work.normed,
                    reinterpret_cast<uint32_t*>(reduction_storage),
                    reinterpret_cast<float*>(reference_storage),
                    local_experts,
                    local_choices,
                    local_count[0]);
              } else {
                reference_moe_gateup<TP, Rows, AlternateGuPartial>(
                    item,
                    weights,
                    work,
                    Rows <= 2 ? reinterpret_cast<uint32_t*>(reduction_storage)
                              : reference_storage,
                    Rows <= 2 ? reinterpret_cast<float*>(reference_storage)
                              : reduction_storage,
                    local_experts,
                    local_choices,
                    local_count[0]);
              }
              grid_signal(item, step.control, 9, call, step.health);
              constexpr bool PackDown =
                  Input == LayerInput::PostAttentionNorm && Rows == 8;
              if (!reference_moe_down<TP, Rows, true, PackDown>(
                      item,
                      weights,
                      work,
                      local_routing,
                      local_experts,
                      local_choices,
                      local_count[0],
                      reinterpret_cast<scalar_t*>(reduction_storage),
                      routed,
                      reinterpret_cast<float*>(reference_storage),
                      step,
                      call))
                return;
            }
          }
          const uint8_t* down = Dense ? weights.w2 : weights.shared2;
          const float down_scale =
              Dense ? weights.w2_scale[0] : weights.shared2_scale[0];
          {
            reference_projection_nk<Rows, SharedI, H, QDim>(
                item,
                down,
                work.intermediate + (Dense ? 0 : Top * I),
                IS,
                work.expert_out + Top * H,
                (Top + 1) * H,
                down_scale,
                reference_storage,
                reduction_storage);
          }
          {
            // All expert and shared down results for these 64 columns were
            // produced by this WG. Only its own work-items need visibility.
            sycl::group_barrier(item.get_group());
          }
          const int r = lid / (H / Groups / 2);
          const int col = wg * (H / Groups) + 2 * (lid % (H / Groups / 2));
          float values[2]{};
          if (lid < Rows * (H / Groups / 2)) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
              float local =
                  float(work.expert_out[(r * (Top + 1) + Top) * H + col + j]);
              if constexpr (!Dense) {
                {
                  local = float(scalar_t(routed[j] + local));
                }
              }
              values[j] = local;
            }
          }
          bool ready = true;
          if constexpr (VerifyBatch && TP == 2) {
            if (!reduce_packet<Rows>(item, values[0], values[1], 1, call, step))
              return;
          } else if (lid < Rows * (H / Groups / 2)) {
            ready = reduce_pair<TP, Rows>(
                values[0], values[1], 1, r, col, pair_tag, step);
          }
          if (ready && lid < Rows * (H / Groups / 2)) {
            step.output[r * H + col] = scalar_t(values[0]);
            step.output[r * H + col + 1] = scalar_t(values[1]);
          }
          finish_layer<PairRows>(item, step, call, pair_tag);
        });
  });
}

// Keep the legacy device argument layout. Padding is a host-selected
// instantiation of this same layer body, never a field of StepPointers.
template <int TP, int Rows>
void dispatch_layer(
    sycl::queue& queue,
    Weights weights,
    Workspace work,
    Step step,
    bool dense,
    bool ignore_padding) {
  if (dense) {
    launch<TP, Rows, true>(queue, weights, work, step);
  } else if constexpr (Rows == 4 || Rows == 8) {
    if (ignore_padding)
      launch<TP, Rows, false, true>(queue, weights, work, step);
    else
      launch<TP, Rows, false>(queue, weights, work, step);
  } else {
    launch<TP, Rows, false>(queue, weights, work, step);
  }
}
}  // namespace vllm::minicpm5::mono
