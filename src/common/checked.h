// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <cstdint>

#ifdef AZAHAR_CHECKED
#include <string>
#include <fmt/format.h>
#endif

/**
 * Checks of what the code keeps to by convention only.
 *
 * The emulated GPU's commands are carried out on a thread of their own while the game goes
 * on, and vertex data is read where the game keeps it. Both rest on rules that no compiler
 * sees: which thread may call what while the decoder has work, and that whoever writes the
 * emulated memory says so first. A place that forgets one of them shows as a wrong picture
 * now and then, long after. A checked build (-DENABLE_CHECKS=ON, which defines
 * AZAHAR_CHECKED) says so where it happens.
 *
 * Two kinds:
 *  - CHECKED: a convention. Where it does not hold, going on would spoil memory or a picture.
 *  - CHECKED_GUESS: a guess of a rule or short cut that is tested now and then. Where it was
 *    wrong the rule is switched off by whoever asked, and the game goes on.
 *
 * What happens then is set by `debug.azahar.checks` (a system property, or a line of the
 * control file, as for the other debug.azahar.* settings):
 *    (not set)   each place is written to the log the first time, and again at its 2nd, 4th,
 *                8th... time, with how often it has come up
 *    stop        a broken convention ends the program, the log written out first
 *    stop-all    a wrong guess does too
 *
 * In any other build all of it compiles to nothing: a condition is not even evaluated.
 */
namespace Common::Checked {

/// What a thread is to the emulated GPU's state
enum class Role : std::uint8_t {
    Other,        ///< Not said: the app's own threads, workers
    Emulation,    ///< Runs the game and hands its GPU commands over
    Decoder,      ///< Carries those commands out
    VulkanWorker, ///< Sends what the decoder recorded to the host GPU
    Present,      ///< Puts finished images on the screen
};

#ifdef AZAHAR_CHECKED

/// Said once by a thread where it starts
void SetRole(Role role);
Role CurrentRole();
const char* RoleName(Role role);

/// Said by the emulated GPU: whether commands were handed over that are not carried out yet
void SetDecoderBusy(bool busy);
bool DecoderBusy();

/// Whether this thread may touch what the decoder works on (the rasterizer cache, the rules
/// that leave work out, the emulated GPU's registers): it is the decoder, or the decoder has
/// nothing to carry out. (The emulation thread waits for that before it calls in.)
bool OnGpuSide();

void Broken(const char* file, int line, const char* condition, const std::string& detail);
void WrongGuess(const char* file, int line, const char* condition, const std::string& detail);

#else

constexpr void SetRole(Role) {}
constexpr void SetDecoderBusy(bool) {}

#endif

} // namespace Common::Checked

#ifdef AZAHAR_CHECKED

#define CHECKED(condition, ...)                                                                    \
    do {                                                                                           \
        if (!(condition)) [[unlikely]] {                                                           \
            ::Common::Checked::Broken(__FILE__, __LINE__, #condition, fmt::format(__VA_ARGS__));   \
        }                                                                                          \
    } while (0)

#define CHECKED_GUESS(condition, ...)                                                              \
    do {                                                                                           \
        if (!(condition)) [[unlikely]] {                                                           \
            ::Common::Checked::WrongGuess(__FILE__, __LINE__, #condition,                          \
                                          fmt::format(__VA_ARGS__));                               \
        }                                                                                          \
    } while (0)

/// What follows works on what the decoder works on: see Common::Checked::OnGpuSide
#define CHECKED_GPU_SIDE(what)                                                                     \
    CHECKED(::Common::Checked::OnGpuSide(), "{} on the {} thread while the decoder has work",      \
            what, ::Common::Checked::RoleName(::Common::Checked::CurrentRole()))

/// What follows is for one thread only
#define CHECKED_ROLE(role, what)                                                                   \
    CHECKED(::Common::Checked::CurrentRole() == ::Common::Checked::Role::role,                     \
            "{} on the {} thread", what,                                                           \
            ::Common::Checked::RoleName(::Common::Checked::CurrentRole()))

#else

#define CHECKED(condition, ...)                                                                    \
    do {                                                                                           \
    } while (0)
#define CHECKED_GUESS(condition, ...)                                                              \
    do {                                                                                           \
    } while (0)
#define CHECKED_GPU_SIDE(what)                                                                     \
    do {                                                                                           \
    } while (0)
#define CHECKED_ROLE(role, what)                                                                   \
    do {                                                                                           \
    } while (0)

#endif
