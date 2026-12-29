// SPDX-License-Identifier: Apache-2.0
/* eg_shim.cpp -- the few core functions the tokenizer translation units call, for a plugin that
 * compiles core/text/tokenizer*.cpp into itself instead of linking the engine.
 *
 * The graft runs the donor (DeepSeek-V4.1) tokenizer with the engine's own implementation, the one
 * rad-tokcheck checked against Hugging Face's ids (engram-work/tokcheck). A plugin links nothing of
 * radiance's, so the logging and file helpers those sources use are defined here: log lines go to
 * the host's logger (eg::logf), files are read whole under the same size cap. */
#include "eg_core.h"
#include "rad_internal.h"

#include <cstdarg>
#include <cstdio>
#include <fstream>
#include <sstream>

namespace rad {

Log log_level() { return Log::Info; }

void log_emit(Log l, const char* file, int line, const char* fmt, ...) {
    (void)file;
    (void)line;
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    eg::logf((int)l, "tokenizer: %s", buf);
}

std::string fmt(const char* f, ...) {
    va_list ap, ap2;
    va_start(ap, f);
    va_copy(ap2, ap);
    const int n = std::vsnprintf(nullptr, 0, f, ap);
    va_end(ap);
    std::string s;
    if (n > 0) {
        s.resize((size_t)n);
        std::vsnprintf(s.data(), (size_t)n + 1, f, ap2);
    }
    va_end(ap2);
    return s;
}

int read_text_file(const std::string& path, std::string& out, size_t cap) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return RAD_E_IO;
    const std::streamoff n = f.tellg();
    if (n < 0) return RAD_E_IO;
    if ((uint64_t)n > (uint64_t)cap) return RAD_E_FORMAT;
    f.seekg(0);
    out.assign((size_t)n, '\0');
    if (n > 0 && !f.read(out.data(), n)) return RAD_E_IO;
    return RAD_OK;
}

}  /* namespace rad */
