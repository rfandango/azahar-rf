// Copyright 2014-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

// Copyright 2014 PPSSPP Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <deque>
#include <tuple>
#include <boost/serialization/deque.hpp>
#include <boost/serialization/split_member.hpp>
#include <boost/serialization/version.hpp>
#include "common/common_types.h"

namespace Common {

template <class T, unsigned int N>
struct ThreadQueueList {
    // TODO(yuriks): If performance proves to be a problem, the std::deques can be replaced with
    //               (dynamically resizable) circular buffers to remove their overhead when
    //               inserting and popping.

    using Priority = unsigned int;

    // Number of priority levels. (Valid levels are [0..NUM_QUEUES).)
    static constexpr Priority NUM_QUEUES = N;
    static constexpr bool USE_BITMASK = (NUM_QUEUES <= 64);

    ThreadQueueList() {
        first = nullptr;
        nonempty_mask = 0;
    }

    // Only for debugging, returns priority level.
    [[nodiscard]] Priority contains(const T& uid) const {
        for (Priority i = 0; i < NUM_QUEUES; ++i) {
            const Queue& cur = queues[i];
            if (std::find(cur.data.cbegin(), cur.data.cend(), uid) != cur.data.cend()) {
                return i;
            }
        }

        return -1;
    }

    [[nodiscard]] bool empty() const {
        if constexpr (USE_BITMASK) {
            return nonempty_mask == 0;
        }
        return get_first() == T();
    }

    [[nodiscard]] T get_first() const {
        if constexpr (USE_BITMASK) {
            if (nonempty_mask == 0) {
                return T();
            }
            const Priority prio = static_cast<Priority>(std::countr_zero(nonempty_mask));
            return queues[prio].data.front();
        }
        const Queue* cur = first;
        while (cur != nullptr) {
            if (!cur->data.empty()) {
                return cur->data.front();
            }
            cur = cur->next_nonempty;
        }

        return T();
    }

    std::pair<Priority, T> pop_first() {
        if constexpr (USE_BITMASK) {
            if (nonempty_mask == 0) {
                return {Priority(), T()};
            }
            const Priority prio = static_cast<Priority>(std::countr_zero(nonempty_mask));
            Queue& q = queues[prio];
            auto tmp = std::move(q.data.front());
            q.data.pop_front();
            if (q.data.empty()) {
                nonempty_mask &= ~(u64{1} << prio);
            }
            return {prio, tmp};
        }
        Queue* cur = first;
        while (cur != nullptr) {
            if (!cur->data.empty()) {
                auto tmp = std::move(cur->data.front());
                cur->data.pop_front();
                Priority prio = static_cast<Priority>(ToIndex(cur));
                return {prio, tmp};
            }
            cur = cur->next_nonempty;
        }

        return {Priority(), T()};
    }

    std::pair<Priority, T> pop_first_better(Priority priority) {
        if constexpr (USE_BITMASK) {
            const u64 better_mask =
                priority >= NUM_QUEUES ? nonempty_mask : (nonempty_mask & ((u64{1} << priority) - 1));
            if (better_mask == 0) {
                return {Priority(), T()};
            }
            const Priority prio = static_cast<Priority>(std::countr_zero(better_mask));
            Queue& q = queues[prio];
            auto tmp = std::move(q.data.front());
            q.data.pop_front();
            if (q.data.empty()) {
                nonempty_mask &= ~(u64{1} << prio);
            }
            return {prio, tmp};
        }
        Queue* cur = first;
        Queue* stop = &queues[priority];
        while (cur < stop) {
            if (!cur->data.empty()) {
                auto tmp = std::move(cur->data.front());
                cur->data.pop_front();
                Priority prio = static_cast<Priority>(ToIndex(cur));
                return {prio, tmp};
            }
            cur = cur->next_nonempty;
        }

        return {Priority(), T()};
    }

    void push_front(Priority priority, const T& thread_id) {
        Queue* cur = &queues[priority];
        cur->data.push_front(thread_id);
        if constexpr (USE_BITMASK) {
            nonempty_mask |= (u64{1} << priority);
        }
    }

    void push_back(Priority priority, const T& thread_id) {
        Queue* cur = &queues[priority];
        cur->data.push_back(thread_id);
        if constexpr (USE_BITMASK) {
            nonempty_mask |= (u64{1} << priority);
        }
    }

    void move(const T& thread_id, Priority old_priority, Priority new_priority) {
        remove(old_priority, thread_id);
        prepare(new_priority);
        push_back(new_priority, thread_id);
    }

    void remove(Priority priority, const T& thread_id) {
        Queue* const cur = &queues[priority];
        const auto iter = std::remove(cur->data.begin(), cur->data.end(), thread_id);
        cur->data.erase(iter, cur->data.end());
        if constexpr (USE_BITMASK) {
            if (cur->data.empty()) {
                nonempty_mask &= ~(u64{1} << priority);
            }
        }
    }

    void rotate(Priority priority) {
        Queue* cur = &queues[priority];

        if (cur->data.size() > 1) {
            cur->data.push_back(std::move(cur->data.front()));
            cur->data.pop_front();
        }
    }

    void clear() {
        queues.fill(Queue());
        first = nullptr;
        nonempty_mask = 0;
    }

    [[nodiscard]] bool empty(Priority priority) const {
        const Queue* cur = &queues[priority];
        return cur->data.empty();
    }

    void prepare(Priority priority) {
        Queue* cur = &queues[priority];
        if (cur->next_nonempty == UnlinkedTag())
            link(priority);
    }

private:
    struct Queue {
        // Points to the next active priority, skipping over ones that have never been used.
        Queue* next_nonempty = UnlinkedTag();
        // Double-ended queue of threads in this priority level
        std::deque<T> data;
    };

    /// Special tag used to mark priority levels that have never been used.
    static Queue* UnlinkedTag() {
        return reinterpret_cast<Queue*>(1);
    }

    void link(Priority priority) {
        Queue* cur = &queues[priority];

        for (int i = priority - 1; i >= 0; --i) {
            if (queues[i].next_nonempty != UnlinkedTag()) {
                cur->next_nonempty = queues[i].next_nonempty;
                queues[i].next_nonempty = cur;
                return;
            }
        }

        cur->next_nonempty = first;
        first = cur;
    }

    // The first queue that's ever been used.
    Queue* first;
    // Bitmask of currently non-empty priority queues (derived state, rebuilt on load).
    u64 nonempty_mask = 0;
    // The priority level queues of thread ids.
    std::array<Queue, NUM_QUEUES> queues;

    s64 ToIndex(const Queue* q) const {
        if (q == nullptr) {
            return -2;
        } else if (q == UnlinkedTag()) {
            return -1;
        } else {
            return q - queues.data();
        }
    }

    Queue* ToPointer(s64 idx) {
        if (idx == -1) {
            return UnlinkedTag();
        } else if (idx < 0) {
            return nullptr;
        } else {
            return &queues[idx];
        }
    }

    friend class boost::serialization::access;
    template <class Archive>
    void save(Archive& ar, const unsigned int file_version) const {
        if constexpr (USE_BITMASK) {
            if (file_version >= 1) {
                ar << nonempty_mask;
                u64 mask = nonempty_mask;
                while (mask != 0) {
                    const Priority idx = static_cast<Priority>(std::countr_zero(mask));
                    mask &= (mask - 1);
                    ar << queues[idx].data;
                }
                return;
            }
        }
        const s64 idx = ToIndex(first);
        ar << idx;
        for (std::size_t i = 0; i < NUM_QUEUES; i++) {
            const s64 idx1 = ToIndex(queues[i].next_nonempty);
            ar << idx1;
            ar << queues[i].data;
        }
    }

    template <class Archive>
    void load(Archive& ar, const unsigned int file_version) {
        if constexpr (USE_BITMASK) {
            if (file_version >= 1) {
                for (std::size_t i = 0; i < NUM_QUEUES; ++i) {
                    queues[i].next_nonempty = UnlinkedTag();
                    queues[i].data.clear();
                }
                first = nullptr;
                ar >> nonempty_mask;
                u64 mask = nonempty_mask;
                while (mask != 0) {
                    const Priority idx = static_cast<Priority>(std::countr_zero(mask));
                    mask &= (mask - 1);
                    link(idx);
                    ar >> queues[idx].data;
                }
                return;
            }
        }
        s64 idx;
        ar >> idx;
        first = ToPointer(idx);
        nonempty_mask = 0;
        for (std::size_t i = 0; i < NUM_QUEUES; i++) {
            ar >> idx;
            queues[i].next_nonempty = ToPointer(idx);
            ar >> queues[i].data;
            if constexpr (USE_BITMASK) {
                if (!queues[i].data.empty()) {
                    nonempty_mask |= (u64{1} << i);
                }
            }
        }
    }

    BOOST_SERIALIZATION_SPLIT_MEMBER()
};

} // namespace Common

namespace boost::serialization {
template <class T, unsigned int N>
struct version<Common::ThreadQueueList<T, N>> {
    typedef mpl::int_<1> type;
    typedef mpl::integral_c_tag tag;
    BOOST_STATIC_CONSTANT(int, value = version::type::value);
};
} // namespace boost::serialization
