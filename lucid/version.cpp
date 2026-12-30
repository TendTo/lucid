/**
 * @author TendTo (https://github.com/TendTo)
 * @copyright 2026 lucid
 * @licence Apache-2.0 license
 * @file
 */
#include "lucid/version.h"

#ifdef NDEBUG
#define LUCID_BUILD_MODE "release"
#else
#define LUCID_BUILD_MODE "debug"
#endif

const char* lucid_status_string =
    LUCID_PROGRAM_NAME ": " LUCID_DESCRIPTION " (version " LUCID_VERSION_STRING ") (build: " LUCID_BUILD_MODE ")";
