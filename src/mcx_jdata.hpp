/***************************************************************************//**
**  \mainpage Monte Carlo eXtreme - GPU accelerated Monte Carlo Photon Migration
**
**  \author Qianqian Fang <q.fang at neu.edu>
**  \copyright Qianqian Fang, 2009-2026
**
**  \section slicense License
**          GPL v3, see LICENSE.txt for details
*******************************************************************************/

/***************************************************************************//**
\file    mcx_jdata.hpp

@brief   C++ helpers to read JSON input with jdai (shared by mcx_jdata.cpp and mcx_shapes.cpp)

The input readers used to walk cJSON trees; these helpers keep cJSON's rules so that
existing input files read the same: member names are matched without regard to case,
a missing number is 0 and a missing string NULL, numbers given as strings "_NaN_",
"_Inf_" and "-_Inf_" are NaN and infinities, and integers saturate at the int range.
Arrays are JSON lists or, after jdai decoding, typed N-D arrays; both are read by index.
*******************************************************************************/

#ifndef _MCEXTREME_JDATA_HPP
#define _MCEXTREME_JDATA_HPP

#include <cmath>
#include <climits>
#include <cstring>
#include <cstdio>
#include <string>

#include "jdai/jdai.hpp"

#ifdef _WIN32
    #define mcx_strcasecmp _stricmp    /* <string.h>; MSVC has no <strings.h> */
#else
    #include <strings.h>
    #define mcx_strcasecmp strcasecmp
#endif

namespace mcxj {

using neurojson::jdata;

/** @brief A member of an object, the name matched without regard to case (as cJSON_GetObjectItem); NULL if absent */
inline const jdata* find(const jdata* obj, const char* key) {
    if (obj == NULL || key == NULL || !obj->is_object()) {
        return NULL;
    }

    const jdata* exact = obj->find(key);

    if (exact) {
        return exact;
    }

    for (const auto& m : obj->members()) {
        if (mcx_strcasecmp(m.first.c_str(), key) == 0) {
            return &m.second;
        }
    }

    return NULL;
}

/** @brief Whether v is a list or a typed N-D array */
inline bool isarray(const jdata* v) {
    return v && (v->is_array() || v->is_ndarray());
}

/** @brief The number of elements of a list (or of the first dimension of an N-D array), members of an object */
inline size_t len(const jdata* v) {
    if (v == NULL) {
        return 0;
    }

    if (v->is_ndarray()) {
        const jdai::NDArray& a = v->nd();
        return a.dims.size() == 1 ? (size_t)a.numel() : (size_t)a.dims[0];
    }

    return (v->is_array() || v->is_object()) ? v->size() : 0;
}

/** @brief A number as cJSON's valuedouble: a number, 1/0 for booleans, the JData special strings, else 0 */
inline double num(const jdata* v) {
    if (v == NULL) {
        return 0.0;
    }

    if (v->is_number()) {
        return v->as_double();
    }

    if (v->is_bool()) {
        return v->as_bool() ? 1.0 : 0.0;
    }

    if (v->is_string()) {
        const std::string& s = v->str();

        if (s == "_NaN_") {
            return NAN;
        } else if (s == "_Inf_") {
            return INFINITY;
        } else if (s == "-_Inf_") {
            return -INFINITY;
        }
    }

    return 0.0;
}

/** @brief A number as cJSON's valueint: truncated, saturated at the int range */
inline int inum(const jdata* v) {
    double d = num(v);

    if (d != d) {
        return 0;
    }

    if (d >= (double)INT_MAX) {
        return INT_MAX;
    }

    if (d <= (double)INT_MIN) {
        return INT_MIN;
    }

    return (int)d;
}

/** @brief A string as cJSON's valuestring: NULL unless v is a string */
inline const char* str(const jdata* v) {
    return (v && v->is_string()) ? v->str().c_str() : NULL;
}

/** @brief Element i of a list (NULL past the end); N-D arrays have no element nodes, use at() */
inline const jdata* item(const jdata* v, size_t i) {
    return (v && v->is_array() && i < v->size()) ? &((*v)[i]) : NULL;
}

/** @brief Element i of a list or of a 1-D N-D array as a number (0 past the end) */
inline double at(const jdata* v, size_t i) {
    if (v == NULL) {
        return 0.0;
    }

    if (v->is_ndarray()) {
        const jdai::NDArray& a = v->nd();
        return (i < a.numel()) ? a.get(i) : 0.0;
    }

    return num(item(v, i));
}

/** @brief Element i as cJSON's valueint */
inline int iat(const jdata* v, size_t i) {
    jdata tmp(at(v, i));
    return inum(&tmp);
}

/**
 * @brief JSON text with raw control characters inside strings escaped (\n, \t, \u00XX)
 *
 * JSON does not allow them, but mcx inputs have long carried them: base64 data wrapped over
 * several lines, and comments that run over a line, which cJSON accepted. Returns false, and
 * leaves out empty, if the text needs no change.
 */
inline bool lenient(const char* text, std::string& out) {
    bool instr = false, changed = false;
    const char* p = text;

    for (; *p; p++) {
        unsigned char c = (unsigned char)*p;

        if (instr && c < 0x20) {
            if (!changed) {
                out.assign(text, p - text);
                changed = true;
            }

            char esc[8];
            snprintf(esc, sizeof(esc), (c == '\n') ? "\\n" : (c == '\t') ? "\\t" : (c == '\r') ? "\\r" : "\\u%04x", c);
            out += esc;
            continue;
        }

        if (c == '"') {
            instr = !instr;
        } else if (instr && c == '\\' && p[1]) {
            if (changed) {
                out += *p;
            }

            p++;
        }

        if (changed) {
            out += *p;
        }
    }

    return changed;
}

} // namespace mcxj

#endif
