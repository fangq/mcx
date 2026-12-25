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
\file    mcx_jdata.cpp

@brief   JSON, BJData and JData input and output of mcx, through jdai

Everything that reads or writes JSON, binary JSON (BJData) or JData-annotated arrays:
the JSON input file and --json fragments, the --dumpjson output, the JNIfTI (.jnii/.bnii)
volumes, the detected photon and trajectory files (.jdt/.jdb), the replay seeds, the
translations and the NeuroJSON.io listing. The library is jdai
(https://github.com/NeuroJSON/jdai), embedded as one header in jdai/jdai.hpp.

The functions keep the C interface of mcx_utils.h; mcx_utils.c stays C.
*******************************************************************************/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <string>
#include <vector>

#include "mcx_jdata.hpp"
#include "mcx_utils.h"
#include "mcx_const.h"
#include "mcx_shapes.h"

using mcxj::jdata;

extern "C" {
    extern char flagset[256];
    extern const char* zipformat[];
    extern const char* outputformat[];
    extern const char outputtype[];
    extern const char* srctypeid[];
    extern const unsigned int mediaformatid[];
    extern const char* mediaformat[];
    extern const char debugflag[];
    extern const char saveflag[];
    extern const char boundarycond[];
    extern const char boundarydetflag[];
    extern char pathsep;
    void mcx_prepdomain(char* filename, Config* cfg);
    void mcx_replayprep(int* detid, float* ppath, History* his, Config* cfg);

    /** bytes of the array the last JData decoding produced, for mcx_loadvolume's size check; (size_t)-1: none */
    size_t mcx_jdata_bytes = (size_t) -1;

    /** the parsed translations of the language chosen with -y (a jdai::Value), NULL for English */
    void* mcx_lang = NULL;
}

/*==============================================================================
  Translations (used in every build, also mcxlab and pmcx)
==============================================================================*/

/**
 * @brief Use the translations of a built-in language, given as JSON text; NULL goes back to English
 * @return 0, or -1 if the text is not valid JSON (English is used then)
 */

int mcx_setlang(const char* json) {
    if (mcx_lang) {
        delete (jdata*)mcx_lang;
        mcx_lang = NULL;
    }

    if (json == NULL) {
        return 0;
    }

    try {
        std::string fixed;

        /* the strings carry raw escape characters (terminal colors) */
        if (mcxj::lenient(json, fixed)) {
            json = fixed.c_str();
        }

        jdata* lang = new jdata(jdai::parse_json(json, strlen(json)));

        /* the strings are either at the top level or in one object named after the language */
        if (lang->is_object() && lang->size() > 0 && lang->members().front().second.is_object()) {
            jdata* sub = new jdata(lang->members().front().second);
            delete lang;
            lang = sub;
        }

        mcx_lang = lang;
    } catch (const std::exception&) {
        return -1;
    }

    return 0;
}

/** @brief The "_LANG_" name of a built-in language given as JSON text */

const char* mcx_langname(const char* json) {
    static std::string name;

    if (json == NULL) {
        return "(none)";
    }

    try {
        std::string fixed;

        if (mcxj::lenient(json, fixed)) {
            json = fixed.c_str();
        }

        jdata lang = jdai::parse_json(json, strlen(json));
        const jdata* v = mcxj::find(&lang, "_LANG_");

        if (v == NULL && lang.is_object() && lang.size() > 0) {
            v = mcxj::find(&lang.members().front().second, "_LANG_");
        }

        name = mcxj::str(v) ? mcxj::str(v) : "(no _LANG_ entry)";
    } catch (const std::exception&) {
        name = "(Invalid JSON)";
    }

    return name.c_str();
}

/** @brief The translation of a message in the language chosen with -y, the message itself if none */

char* T_(const char* key) {
    if (mcx_lang && key) {
        const char* s = mcxj::str(mcxj::find((const jdata*)mcx_lang, key));

        if (s) {
            return (char*)s;
        }
    }

    return (char*)key;
}

#ifndef MCX_CONTAINER

/*==============================================================================
  Helpers
==============================================================================*/

namespace {

/** a member of parent, else the member named idfull at the root (inputs may give "Domain.Dim" there) */
struct JsonInput {
    const jdata* root;

    const jdata* obj(const jdata* parent, const char* id, const char* idfull) const {
        const jdata* v = mcxj::find(parent, id);
        return (v || idfull == NULL) ? v : mcxj::find(root, idfull);
    }
    double num(const jdata* parent, const char* id, const char* idfull, double fallback) const {
        const jdata* v = obj(parent, id, idfull);
        return v ? mcxj::num(v) : fallback;
    }
    int inum(const jdata* parent, const char* id, const char* idfull, int fallback) const {
        const jdata* v = obj(parent, id, idfull);
        return v ? mcxj::inum(v) : fallback;
    }
    /** a string member; NULL if it is not a string, fallback if it is absent */
    const char* str(const jdata* parent, const char* id, const char* idfull, const char* fallback) const {
        const jdata* v = obj(parent, id, idfull);
        return v ? mcxj::str(v) : fallback;
    }
    /** a string member that must be a string when present */
    const char* needstr(const jdata* parent, const char* id, const char* idfull, const char* fallback) const {
        const char* s = str(parent, id, idfull, fallback);

        if (s == NULL) {
            char msg[MAX_PATH_LENGTH];
            snprintf(msg, MAX_PATH_LENGTH, "%s must be a string", idfull ? idfull : id);
            MCX_ERROR(-1, msg);
        }

        return s;
    }
};

/** whether a file name is a JNIfTI or JData volume file (which gives its own dimensions) */
bool mcx_isjdatafile(const char* filename) {
    const char* ext = strrchr(filename, '.');
    const char* exts[] = {".jnii", ".bnii", ".jdt", ".jdb", ".bjd", ".jdat"};

    for (size_t i = 0; ext && i < sizeof(exts) / sizeof(exts[0]); i++) {
        if (mcx_strcasecmp(ext, exts[i]) == 0) {
            return true;
        }
    }

    return false;
}

/** a row (list or 1-D array) of at least minlen numbers */
void mcx_json_needrow(const jdata* row, size_t minlen, const char* path) {
    if (!mcxj::isarray(row) || mcxj::len(row) < minlen) {
        char msg[MAX_PATH_LENGTH];
        snprintf(msg, MAX_PATH_LENGTH, "%s must be an array of at least %d numbers", path, (int)minlen);
        MCX_ERROR(-1, msg);
    }
}

/** bytes of a JData element type, 0 if it is not a numeric one */
int mcx_jdata_typesize(const std::string& type) {
    jdai::DType t;

    if (type == "uchar") {
        return 1;
    }

    if (!jdai::dtype_from_name(type, t) || t == jdai::DType::Half) {
        return 0;
    }

    return (int)jdai::dtype_size(t);
}

/** the JData element type of a name ("uint8", "single", ...) */
jdai::DType mcx_dtype(const char* type) {
    jdai::DType t = jdai::DType::UInt8;

    if (!jdai::dtype_from_name(type, t)) {
        MCX_ERROR(-1, "unsupported JData array type");
    }

    return t;
}

/**
 * The JData form of an older mcx file: an uncompressed array written as a base64 string in
 * _ArrayData_ (not part of the JData specification, which stores it as _ArrayZipType_ "base64")
 */
jdata mcx_jdata_legacy(const jdata& obj) {
    const jdata* data = mcxj::find(&obj, "_ArrayData_");

    if (data == NULL || !data->is_string()) {
        return obj;
    }

    jdata fixed = jdata::object();

    for (const auto& m : obj.members()) {
        if (m.first == "_ArrayData_") {
            fixed["_ArrayZipType_"] = "base64";
            fixed["_ArrayZipData_"] = m.second;
        } else if (m.first != "_ArrayZipType_" && m.first != "_ArrayZipData_" && m.first != "_ArrayZipSize_") {
            fixed[m.first] = m.second;
        }
    }

    return fixed;
}

/**
 * @brief Decode a JData array (an annotated object, or a typed array of a binary file) into a
 *        malloc'ed buffer in row-major order
 *
 * @param[in] obj: the array node
 * @param[out] vol: the data, replacing (and freeing) a previous buffer
 * @param[out] ndim, dims: its dimensions (at most maxdim are stored)
 * @param[out] type: its JData type name
 * @param[in] setmedia: infer the volume format (cfg->mediabyte) from the type unless -K or Domain.MediaFormat gave it
 */
int mcx_jdecode(const jdata* obj, void** vol, int* ndim, uint* dims, int maxdim, std::string& type, Config* cfg, int setmedia) {
    jdata arr;
    size_t elemnum = 1;
    bool islist = false;

    mcx_jdata_bytes = 0;

    if (obj && obj->is_ndarray()) {
        arr = *obj;
        type = jdai::dtype_name(arr.nd().dtype);
    } else {
        if (obj == NULL || !obj->is_object()) {
            MCX_ERROR(-1, "a JData array must be an object with _ArrayType_, _ArraySize_ and _ArrayData_ or _ArrayZipData_");
        }

        const jdata* vtype = mcxj::find(obj, "_ArrayType_");
        const jdata* vsize = mcxj::find(obj, "_ArraySize_");
        const jdata* vdata = mcxj::find(obj, "_ArrayData_");
        const jdata* ztype = vdata ? NULL : mcxj::find(obj, "_ArrayZipType_");

        if (vdata == NULL) {
            vdata = mcxj::find(obj, "_ArrayZipData_");
        }

        /* every annotation is checked before any of it is used */
        if (!mcxj::str(vtype) || mcx_jdata_typesize(vtype->str()) == 0) {
            MCX_ERROR(-1, "a JData array needs an _ArrayType_ naming a numeric type, such as \"uint8\" or \"single\"");
        }

        if (vsize == NULL || !(mcxj::isarray(vsize) || vsize->is_number())) {
            MCX_ERROR(-1, "a JData array needs an _ArraySize_ of positive integers");
        }

        if (ztype && (!ztype->is_string() || !(vdata && (vdata->is_string() || vdata->is_ndarray() || vdata->is_array())))) {
            MCX_ERROR(-1, "_ArrayZipType_ and _ArrayZipData_ must both be strings");
        }

        if (vdata == NULL) {
            MCX_ERROR(-1, "No _ArrayZipData_ or _ArrayData_ field is found");
        }

        type = vtype->str();

        /* a 1-D size may be written as a plain number */
        size_t n = vsize->is_number() ? 1 : mcxj::len(vsize);

        if (n < 1) {
            MCX_ERROR(-1, "a JData array needs an _ArraySize_ of positive integers");
        }

        for (size_t i = 0; i < n; i++) {
            double d = vsize->is_number() ? mcxj::num(vsize) : mcxj::at(vsize, i);

            if (!(d >= 1 && d <= 2147483647.0 && d == floor(d))) {
                MCX_ERROR(-1, "a JData array needs an _ArraySize_ of positive integers");
            }

            elemnum *= (size_t)d;

            if (elemnum > ((size_t)1 << 40)) {
                MCX_ERROR(-1, "the JData array is too large");
            }
        }

        /* compressed in chunks (_ArrayChunks_): a list of payloads, which jdai checks and joins */
        if (vdata->is_array() && !ztype) {
            islist = true;

            if (vdata->size() > 0 && !(*vdata)[0].is_number() && !(*vdata)[0].is_bool()) {
                MCX_ERROR(-1, "JData array constructs are not supported");
            }

            if (vdata->size() > elemnum) {
                MCX_ERROR(-1, "the JData array holds more values than its _ArraySize_ says");
            }
        } else if (!vdata->is_string() && !vdata->is_ndarray() && !vdata->is_array()) {
            MCX_ERROR(-1, "JData array constructs are not supported");
        }

        /* any codec of the embedded jdai: the -Z methods, and slabelac/labelac (label volumes) */
        if (ztype && !jdai::codec::has_method(ztype->str().c_str())) {
            char msg[MAX_PATH_LENGTH];
            snprintf(msg, MAX_PATH_LENGTH, "the JData array uses an unsupported _ArrayZipType_ (%s)", ztype->str().c_str());
            MCX_ERROR(-1, msg);
        }

        jdai::DecodeOptions dopt;
        dopt.order = jdai::DecodeOptions::RowMajor;

        try {
            jdata fixed = mcx_jdata_legacy(*obj);

            /* a list shorter than _ArraySize_ fills the start of a zero-filled array */
            if (islist && vdata->size() < elemnum) {
                jdata& d = fixed["_ArrayData_"];

                while (d.size() < elemnum) {
                    d.push_back(0);
                }
            }

            if (!jdai::jdata_decode_array(fixed, arr, dopt) || !arr.is_ndarray()) {
                MCX_ERROR(-1, "the JData array data could not be decoded");
            }
        } catch (const jdai::Error& e) {
            char msg[MAX_PATH_LENGTH];
            snprintf(msg, MAX_PATH_LENGTH, "the JData array data could not be decoded: %s", e.what());
            MCX_ERROR(-1, msg);
        }
    }

    /* only infer the media format from the array type if the input did not set it */
    if (setmedia && !flagset['K']) {
        if (type.find("int8") != std::string::npos) {
            cfg->mediabyte = 1;
        } else if (type.find("int16") != std::string::npos) {
            cfg->mediabyte = 2;
        } else if (type.find("int64") != std::string::npos && cfg->mediabyte == MEDIA_2LABEL_SPLIT) {
            cfg->mediabyte = MEDIA_2LABEL_SPLIT;
        } else if (type.find("double") != std::string::npos || type.find("int64") != std::string::npos) {
            MCX_ERROR(-1, "8-byte volume array is not supported");
        } else {
            cfg->mediabyte = 4;
        }
    }

    jdai::NDArray nd = arr.nd().to_order(jdai::Order::RowMajor);

    if (nd.complex) {
        MCX_ERROR(-1, "complex JData arrays are not supported");
    }

    /* an integer list read into a volume has the width of the volume format, as before */
    if (islist && setmedia && (cfg->mediabyte == 1 || cfg->mediabyte == 2 || cfg->mediabyte == 4 || cfg->mediabyte == MEDIA_2LABEL_SPLIT)
            && jdai::dtype_is_integer(nd.dtype)) {
        jdai::DType want = (cfg->mediabyte == 1) ? jdai::DType::UInt8 : (cfg->mediabyte == 2) ? jdai::DType::UInt16 :
                           (cfg->mediabyte == 4) ? jdai::DType::UInt32 : jdai::DType::UInt64;

        if (want != nd.dtype) {
            jdai::NDArray conv = jdai::NDArray::make(want, nd.dims);

            for (uint64_t k = 0; k < nd.numel(); k++) {
                double v = nd.get(k);

                switch (want) {
                    case jdai::DType::UInt8:
                        conv.mutable_data<uint8_t>()[k] = (uint8_t)(int64_t)v;
                        break;

                    case jdai::DType::UInt16:
                        conv.mutable_data<uint16_t>()[k] = (uint16_t)(int64_t)v;
                        break;

                    case jdai::DType::UInt32:
                        conv.mutable_data<uint32_t>()[k] = (uint32_t)(int64_t)v;
                        break;

                    default:
                        conv.mutable_data<uint64_t>()[k] = (uint64_t)(int64_t)v;
                }
            }

            nd = conv;
        }
    }

    *ndim = (int)nd.dims.size();

    for (int i = 0; i < *ndim && i < maxdim; i++) {
        dims[i] = (uint)nd.dims[i];
    }

    if (*vol) {
        free(*vol);
    }

    *vol = malloc(nd.nbytes() > 0 ? nd.nbytes() : 1);
    memcpy(*vol, nd.bytes(), nd.nbytes());
    mcx_jdata_bytes = nd.nbytes();
    cfg->isrowmajor = 1;

    if (!islist && obj && !obj->is_ndarray() && mcx_jdata_bytes < elemnum * (size_t)mcx_jdata_typesize(type)) {
        MCX_ERROR(-1, "the JData array holds fewer values than its _ArraySize_ says");
    }

    return 0;
}

/** the codec name of a -Z zip method index */
const char* mcx_zipname(int zipid) {
    return (zipid >= 0 && zipid < 7) ? zipformat[zipid] : "zlib";
}

/**
 * The save settings of a file: the -Z codec and the --jdata options. "base64" (-Z base64) means
 * no compression: JSON stores the bytes as base64 text (_ArrayZipType_ "base64"), BJData stores
 * typed arrays. isvolume: the chunk settings apply (the volume of a .jnii/.bnii file)
 */
neurojson::SaveOptions mcx_saveopt(Config* cfg, bool isbjd, bool isvolume) {
    neurojson::SaveOptions o;
    const char* method = mcx_zipname(cfg->zipid);

    o.format = isbjd ? jdai::Format::BJData : jdai::Format::JSON;
    o.mmap = neurojson::SaveOptions::MmapOff;
    o.jdata.compression = (cfg->zipid == zmBase64) ? (isbjd ? "" : "base64") : method;
    o.jdata.level = (cfg->zipid == zmBase64) ? 0 : cfg->ziplevel; /* for base64, jdai's level is zmat's line-wrapping mode */
    o.jdata.threads = cfg->zipthread;
    o.jdata.compress_min = cfg->zipmin;
    o.jdata.shuffle = cfg->zipshuffle;
    o.jdata.keep_order = true;
    o.jdata.enums = false;
    o.json.indent = "\t";
    o.json.nonfinite = jdai::JsonWriteOptions::NonFiniteJData;
    o.json.final_newline = true;
    o.binary.align = (size_t)cfg->bjalign;
    /* lists of objects (Info.Media) as plain BJData: older readers, such as jsonlab 2.9.8, have no SoA records */
    o.binary.soa = jdai::WriteOptions::SoAOff;

    if (isvolume) {
        if (cfg->zipchunkndim < 0) {
            o.jdata.chunk_auto = true;
        } else {
            for (int i = 0; i < cfg->zipchunkndim; i++) {
                o.jdata.chunks.push_back(cfg->zipchunks[i]);
            }
        }

        o.jdata.chunk_index = (cfg->zipindex != 0);
        o.jdata.chunk_constants = (cfg->zipconst != 0);
    }

    return o;
}

/** an N-D array over an mcx buffer (not copied: the buffer must outlive the save) */
jdata mcx_ndarray(const void* data, jdai::DType t, const std::vector<uint64_t>& dims, bool iscol) {
    jdai::NDArray a;
    a.dtype = t;
    a.dims = dims;
    a.order = iscol ? jdai::Order::ColMajor : jdai::Order::RowMajor;
    a.buf.data = (uint8_t*)data;
    a.buf.size = a.nbytes();
    return jdata(a);
}

/** a list of n floats (a JSON list, not a typed array) */
jdata mcx_floatlist(const float* v, int n) {
    jdata arr = jdata::array();

    for (int i = 0; i < n; i++) {
        arr.push_back(v[i]);
    }

    return arr;
}

/** a list of n integers */
template <typename T>
jdata mcx_intlist(const T* v, int n) {
    jdata arr = jdata::array();

    for (int i = 0; i < n; i++) {
        arr.push_back(v[i]);
    }

    return arr;
}

/** a list of strings */
jdata mcx_strlist(std::initializer_list<const char*> items) {
    jdata arr = jdata::array();

    for (const char* s : items) {
        arr.push_back(s);
    }

    return arr;
}

/** save a document to a file, compressing its arrays; the compression ratio is printed as before */
void mcx_jsave(const jdata& root, const char* fname, const neurojson::SaveOptions& o, bool append, size_t rawbytes, Config* cfg) {
    std::string bytes;
    bool zipped = !o.jdata.compression.empty() && o.jdata.compression != "base64";

    if (rawbytes && !cfg->isdumpjson) {
        MCX_FPRINTF(cfg->flog, "%s [%s] ...", T_("compressing data"), o.jdata.compression.empty() ? "none" : o.jdata.compression.c_str());
    }

    try {
        bytes = jdai::save_bytes(root, o);
    } catch (const std::exception& e) {
        char msg[MAX_PATH_LENGTH];
        snprintf(msg, MAX_PATH_LENGTH, "error when converting to JSON: %s", e.what());
        MCX_ERROR(-1, msg);
    }

    if (rawbytes && !cfg->isdumpjson) {
        /* JSON files hold base64 text: their size is the size "after encoding" */
        MCX_FPRINTF(cfg->flog, "%s: %.1f%%\n", T_((zipped && o.format == jdai::Format::BJData) ? "compression ratio" : "after encoding"), bytes.size() * 100.f / rawbytes);
    }

    if (!strcmp(fname, "-")) {
        fwrite(bytes.data(), 1, bytes.size(), cfg->flog);
        return;
    }

    FILE* fp = fopen(fname, append ? "ab" : "wb");

    if (fp == NULL) {
        MCX_ERROR(-2, "can not save data to disk");
    }

    fwrite(bytes.data(), 1, bytes.size(), fp);
    fclose(fp);
}

/** read a whole file */
bool mcx_readfile(const char* fname, std::string& buf) {
    FILE* fp = fopen(fname, "rb");

    if (fp == NULL) {
        return false;
    }

    char chunk[65536];
    size_t n;

    while ((n = fread(chunk, 1, sizeof(chunk), fp)) > 0) {
        buf.append(chunk, n);
    }

    fclose(fp);
    return true;
}

/** parse JSON text, printing the text around an error; NULL if it is not valid */
jdata* mcx_jparse(const char* text, bool showerror) {
    std::string fixed;

    if (mcxj::lenient(text, fixed)) {
        text = fixed.c_str();
    }

    try {
        return new jdata(jdai::parse_json(text, strlen(text)));
    } catch (const jdai::Error& e) {
        size_t len = strlen(text);

        if (showerror && e.pos() < len) {
            size_t pos = e.pos(), from = (pos >= 50) ? pos - 50 : 0;
            MCX_FPRINTF(stderr, "%.*s<error>%.50s\n", (int)(pos - from), text + from, text + pos);
        }
    } catch (const std::exception&) {
    }

    return NULL;
}

} // namespace

/*==============================================================================
  JSON input
==============================================================================*/

namespace {

/**
 * One source field (Pos, Dir, Param1 or Param2): a row for the first source, or an Nsrc-row
 * array whose later rows are the additional sources (cfg->srcdata)
 */
struct SourceRows {
    const jdata* first = NULL;    /**< the row of the first source */
    const jdata* rows = NULL;     /**< the Nsrc-row array, NULL for a single row */
};

SourceRows mcx_sourcerows(const jdata* field, Config* cfg, const char* path, size_t minlen) {
    SourceRows r;

    if (!field || !field->is_array()) {
        return r;
    }

    if (field->size() > 0 && (*field)[0].is_array()) {
        if (cfg->srcdata && (int)cfg->extrasrclen != (int)field->size() - 1) {
            MCX_ERROR(-1, "Length of sub-elements of Pos/Dir/Param1/Param2 must match");
        }

        if (cfg->srcdata == NULL) {
            cfg->extrasrclen = (int)field->size() - 1;
        }

        r.rows = field;
        r.first = &(*field)[0];
    } else {
        r.first = field;
    }

    mcx_json_needrow(r.first, minlen, path);
    return r;
}

/** the additional sources, allocated when first needed */
ExtraSrc* mcx_extrasrc(Config* cfg) {
    if (cfg->srcdata == NULL) {
        cfg->srcdata = (ExtraSrc*)calloc(sizeof(ExtraSrc), cfg->extrasrclen);
    }

    return cfg->srcdata;
}

/** x, y, z and w of a row of 1 to 4 numbers; absent ones are left as they are */
void mcx_readrow(const jdata* row, float4* v) {
    size_t n = mcxj::len(row);
    float* f = &(v->x);

    for (size_t i = 0; i < n && i < 4; i++) {
        f[i] = (float)mcxj::at(row, i);
    }
}

/** a source field of 1-4 numbers per row: the first row into first, later rows into srcdata[].field */
void mcx_readsourcefield(const jdata* field, Config* cfg, const char* path, size_t minlen, float4* first, size_t offset, bool subtract) {
    SourceRows r = mcx_sourcerows(field, cfg, path, minlen);

    if (r.first == NULL) {
        return;
    }

    mcx_readrow(r.first, first);

    if (cfg->extrasrclen == 0) {
        return;
    }

    ExtraSrc* src = mcx_extrasrc(cfg);

    if (r.rows == NULL) {
        /* a single row given with multiple sources applies to all of them (but not Pos) */
        if (!subtract) {
            for (int i = 0; i < (int)cfg->extrasrclen; i++) {
                *(float4*)((char*)(src + i) + offset) = *first;
            }
        }

        return;
    }

    for (int i = 0; i < (int)cfg->extrasrclen && i + 1 < (int)r.rows->size(); i++) {
        const jdata* row = &(*r.rows)[i + 1];
        float4* v = (float4*)((char*)(src + i) + offset);

        mcx_json_needrow(row, minlen, path);
        mcx_readrow(row, v);

        if (subtract) { /* Pos of additional sources: 1-based unless Domain.OriginType is 1 */
            v->x -= (!cfg->issrcfrom0);
            v->y -= (!cfg->issrcfrom0);
            v->z -= (!cfg->issrcfrom0);
        }
    }
}

/** a JData array member given to --jdata / Session.JData: the chunk shape */
void mcx_setchunks(Config* cfg, const char* spec) {
    if (!strcmp(spec, "auto")) {
        cfg->zipchunkndim = -1;
        return;
    }

    cfg->zipchunkndim = 0;

    if (!strcmp(spec, "0") || !strcmp(spec, "none") || spec[0] == '\0') {
        return;
    }

    const char* p = spec;

    while (*p && cfg->zipchunkndim < 8) {
        char* end = NULL;
        long v = strtol(p, &end, 10);

        if (end == p || v <= 0) {
            MCX_ERROR(-1, "the chunk shape of --jdata must be 'auto', 0 or positive integers such as 64x64x64");
        }

        cfg->zipchunks[(int)cfg->zipchunkndim++] = (unsigned int)v;
        p = end;

        if (*p == 'x' || *p == 'X' || *p == ',' || *p == '*') {
            p++;
        } else if (*p) {
            MCX_ERROR(-1, "the chunk shape of --jdata must be 'auto', 0 or positive integers such as 64x64x64");
        }
    }
}

/** one --jdata key=value setting; returns 0, or -1 for an unknown key */
int mcx_setjdataopt(Config* cfg, const std::string& key, const std::string& val) {
    std::string k;

    for (char c : key) {
        k += (char)tolower((int)c);
    }

    long v = atol(val.c_str());

    if (k == "level") {
        cfg->ziplevel = (int)v;
    } else if (k == "thread" || k == "threads") {
        cfg->zipthread = (int)v;
    } else if (k == "chunk" || k == "chunks") {
        mcx_setchunks(cfg, val.c_str());
    } else if (k == "index" || k == "chunkindex") {
        cfg->zipindex = (v != 0);
    } else if (k == "const" || k == "chunkconst") {
        cfg->zipconst = (v != 0);
    } else if (k == "shuffle") {
        cfg->zipshuffle = (int)v;
    } else if (k == "min" || k == "compressmin") {
        cfg->zipmin = (unsigned int)(v < 0 ? 0 : v);
    } else if (k == "align") {
        cfg->bjalign = (int)(v < 0 ? 0 : v);
    } else {
        return -1;
    }

    return 0;
}

/** Session.JData: {"Level":..,"Thread":..,"Chunks":[..]|"auto","ChunkIndex":..,"ChunkConst":..,"Shuffle":..,"CompressMin":..,"Align":..} */
void mcx_loadjdataopt(const jdata* opt, Config* cfg) {
    if (!opt || !opt->is_object()) {
        return;
    }

    for (const auto& m : opt->members()) {
        std::string val;

        if (m.second.is_string()) {
            val = m.second.str();
        } else if (mcxj::isarray(&m.second)) {
            for (size_t i = 0; i < mcxj::len(&m.second); i++) {
                val += (i ? "x" : "") + std::to_string((long)mcxj::at(&m.second, i));
            }

            if (val.empty()) {
                val = "0";
            }
        } else {
            val = std::to_string((long)mcxj::num(&m.second));
        }

        if (mcx_setjdataopt(cfg, m.first, val)) {
            char msg[MAX_PATH_LENGTH];
            snprintf(msg, MAX_PATH_LENGTH, "unknown setting Session.JData.%s", m.first.c_str());
            MCX_ERROR(-1, msg);
        }
    }
}

int mcx_loadjson_doc(const jdata& rootdoc, Config* cfg) {
    const jdata* root = &rootdoc;
    JsonInput J = {root};
    unsigned int i;
    char filename[MAX_FULL_PATH] = {'\0'};

    const jdata* Domain  = mcxj::find(root, "Domain");
    const jdata* Optode  = mcxj::find(root, "Optode");
    const jdata* Session = mcxj::find(root, "Session");
    const jdata* Forward = mcxj::find(root, "Forward");
    const jdata* Shapes  = mcxj::find(root, "Shapes");

    /* RootPath locates the input files, such as Domain.VolumeFile, which is read before the Session section */
    if (Session && cfg->rootpath[0] == '\0') {
        strncpy(cfg->rootpath, J.needstr(Session, "RootPath", "Session.RootPath", ""), MAX_PATH_LENGTH - 1);
    }

    if (Domain) {
        const jdata* val = J.obj(Domain, "VolumeFile", "Domain.VolumeFile");

        if (val) {
            char volfile[MAX_PATH_LENGTH] = {'\0'};
            const char* s = mcxj::str(val);

            if (s == NULL) {
                MCX_ERROR(-1, "Domain.VolumeFile must be a string");
            }

            strncpy(volfile, s, MAX_PATH_LENGTH - 1);

            if (cfg->rootpath[0]) {
                snprintf(filename, MAX_FULL_PATH, "%s%c%s", cfg->rootpath, pathsep, volfile);
            } else {
                strncpy(filename, volfile, MAX_PATH_LENGTH);
            }
        }

        if (!flagset['K'] && J.obj(Domain, "MediaFormat", "Domain.MediaFormat")) {
            cfg->mediabyte = mcx_keylookup((char*)J.needstr(Domain, "MediaFormat", "Domain.MediaFormat", "byte"), mediaformat);

            if ((int)cfg->mediabyte == -1) {
                MCX_ERROR(-1, T_("Unsupported media format"));
            }

            cfg->mediabyte = mediaformatid[cfg->mediabyte];
            flagset['K'] = 1; /* keep the format when the JData volume type is decoded */
        }

        if (!flagset['u']) {
            cfg->unitinmm = J.num(Domain, "LengthUnit", "Domain.LengthUnit", 1.f);
        }

        const jdata* meds = J.obj(Domain, "Media", "Domain.Media");

        if (meds && mcxj::len(meds) > 0) {
            cfg->medianum = (unsigned int)mcxj::len(meds);

            if (cfg->prop) {
                free(cfg->prop);
            }

            cfg->prop = (Medium*)malloc(sizeof(Medium) * cfg->medianum);

            for (i = 0; i < cfg->medianum; i++) {
                const jdata* med = mcxj::item(meds, i);

                if (med && med->is_object()) {
                    const char* need[] = {"mua", "mus", "g", "n"};
                    const char* msg[] = {"You must specify absorption coeff, default in 1/mm", "You must specify scattering coeff, default in 1/mm",
                                         "You must specify anisotropy [0-1]", "You must specify refractive index"
                                        };
                    float* f = &(cfg->prop[i].mua);

                    for (int k = 0; k < 4; k++) {
                        const jdata* v = mcxj::find(med, need[k]);

                        if (v == NULL) {
                            MCX_ERROR(-1, msg[k]);
                        }

                        f[k] = (float)mcxj::num(v);
                    }
                } else if (mcxj::isarray(med)) {
                    mcx_json_needrow(med, 4, "each Domain.Media row");
                    cfg->prop[i].mua = mcxj::at(med, 0);
                    cfg->prop[i].mus = mcxj::at(med, 1);
                    cfg->prop[i].g = mcxj::at(med, 2);
                    cfg->prop[i].n = mcxj::at(med, 3);
                } else {
                    MCX_ERROR(-1, "Session.Media must be either an array of objects or array of 4-elem numerical arrays");
                }
            }
        }

        meds = J.obj(Domain, "MieScatter", "Domain.MieScatter");

        if (meds && mcxj::len(meds) > 0) {
            cfg->polmedianum = (unsigned int)mcxj::len(meds);

            if (cfg->polprop) {
                free(cfg->polprop);
            }

            cfg->polprop = (POLMedium*)calloc(cfg->polmedianum, sizeof(POLMedium));

            for (i = 0; i < cfg->polmedianum; i++) {
                const jdata* med = mcxj::item(meds, i);
                const char* keys[] = {"mua", "radius", "rho", "nsph", "nmed"};
                const char* msg[] = {"You must specify absorption coeff, default in 1/mm", "You must specify sphere particle radius, default in micron",
                                     "You must specify particle volume density default in 1/micron^3", "You must specify particle sphere refractive index",
                                     "You must specify particle background medium refractive index"
                                    };
                float* f[] = {&cfg->polprop[i].mua, &cfg->polprop[i].r, &cfg->polprop[i].rho, &cfg->polprop[i].nsph, &cfg->polprop[i].nmed};

                if (!(med && med->is_object()) && !mcxj::isarray(med)) {
                    MCX_ERROR(-1, "Domain.MieScatter must be either an array of objects or array of 5-elem numerical arrays");
                }

                for (int k = 0; k < 5; k++) {
                    if (med->is_object()) {
                        const jdata* v = mcxj::find(med, keys[k]);

                        if (v == NULL) {
                            MCX_ERROR(-1, msg[k]);
                        }

                        *f[k] = (float)mcxj::num(v);
                    } else {
                        *f[k] = (float)mcxj::at(med, k);
                    }
                }
            }
        }

        val = J.obj(Domain, "Dim", "Domain.Dim");

        if (mcxj::isarray(val) && mcxj::len(val) >= 3) {
            cfg->dim.x = mcxj::iat(val, 0);
            cfg->dim.y = mcxj::iat(val, 1);
            cfg->dim.z = mcxj::iat(val, 2);
        } else if (!Shapes && !mcx_isjdatafile(filename) && (!(cfg->extrajson && cfg->extrajson[0] == '_'))) {
            MCX_ERROR(-1, "You must specify the dimension of the volume");
        }

        val = J.obj(Domain, "Step", "Domain.Step");

        if (val) {
            if (mcxj::len(val) >= 3) {
                cfg->steps.x = mcxj::at(val, 0);
                cfg->steps.y = mcxj::at(val, 1);
                cfg->steps.z = mcxj::at(val, 2);
            } else {
                MCX_ERROR(-1, "Domain::Step has incorrect element numbers");
            }
        }

        if (cfg->steps.x != cfg->steps.y || cfg->steps.y != cfg->steps.z) {
            MCX_ERROR(-9, "MCX currently does not support anisotropic voxels");
        }

        if (cfg->steps.x != 1.f && cfg->unitinmm == 1.f) {
            cfg->unitinmm = cfg->steps.x;
        }

        /* non-uniform grids: Domain.VoxelSize.Dx/Dy/Dz, one spacing for all, or one per voxel */
        val = J.obj(Domain, "VoxelSize", "Domain.VoxelSize");

        if (val) {
            const char* axis[3][2] = {{"Dx", "Domain.VoxelSize.Dx"}, {"Dy", "Domain.VoxelSize.Dy"}, {"Dz", "Domain.VoxelSize.Dz"}};
            float* step[3] = {&cfg->steps.x, &cfg->steps.y, &cfg->steps.z};
            float** spacing[3] = {&cfg->dx, &cfg->dy, &cfg->dz};
            unsigned int dim[3] = {cfg->dim.x, cfg->dim.y, cfg->dim.z};

            for (int a = 0; a < 3; a++) {
                const jdata* d = J.obj(val, axis[a][0], axis[a][1]);
                size_t len = mcxj::len(d);

                if (!mcxj::isarray(d) || len < 1) {
                    continue;
                }

                if (len == 1) {
                    *step[a] = -1.0f;
                } else if (len == dim[a]) {
                    *step[a] = -2.0f;
                } else {
                    char msg[MAX_PATH_LENGTH];
                    snprintf(msg, MAX_PATH_LENGTH, "Domain::VoxelSize::%s has incorrect element numbers", axis[a][0]);
                    MCX_ERROR(-1, msg);
                }

                *spacing[a] = (float*)malloc(sizeof(float) * len);

                for (size_t k = 0; k < len; k++) {
                    (*spacing[a])[k] = mcxj::at(d, k);
                }
            }
        }

        val = J.obj(Domain, "InverseCDF", "Domain.InverseCDF");

        if (val) {
            int nphase = (int)mcxj::len(val);
            cfg->nphase = nphase + 2; /*left-/right-ends are excluded, so added 2*/

            if (cfg->invcdf) {
                free(cfg->invcdf);
            }

            cfg->invcdf = (float*)calloc(cfg->nphase, sizeof(float));
            cfg->invcdf[0] = -1.f; /*left end is always -1.f,right-end is always 1.f*/

            for (i = 1; i <= (unsigned int)nphase; i++) {
                cfg->invcdf[i] = mcxj::at(val, i - 1);

                if (cfg->invcdf[i] < cfg->invcdf[i - 1] || cfg->invcdf[i] > 1.f || cfg->invcdf[i] < -1.f) {
                    MCX_ERROR(-1, "Domain.InverseCDF contains invalid data; it must be a monotonically increasing vector with all values between -1 and 1");
                }
            }

            cfg->invcdf[nphase + 1] = 1.f; /*left end is always -1.f,right-end is always 1.f*/
            cfg->invcdf[cfg->nphase - 1] = 1.f;
        }

        const char* boxname[2][2] = {{"CacheBoxP0", "Domain.CacheBoxP0"}, {"CacheBoxP1", "Domain.CacheBoxP1"}};
        decltype(&cfg->crop0) box[2] = {&cfg->crop0, &cfg->crop1};

        for (int b = 0; b < 2; b++) {
            val = J.obj(Domain, boxname[b][0], boxname[b][1]);

            if (val) {
                if (mcxj::len(val) >= 3) {
                    box[b]->x = mcxj::iat(val, 0);
                    box[b]->y = mcxj::iat(val, 1);
                    box[b]->z = mcxj::iat(val, 2);
                } else {
                    char msg[MAX_PATH_LENGTH];
                    snprintf(msg, MAX_PATH_LENGTH, "Domain::%s has incorrect element numbers", boxname[b][0]);
                    MCX_ERROR(-1, msg);
                }
            }
        }

        val = J.obj(Domain, "OriginType", "Domain.OriginType");

        if (val && cfg->issrcfrom0 == 0) {
            cfg->issrcfrom0 = mcxj::inum(val);
        }

        if (cfg->sradius > 0.f) {
            cfg->crop0.x = MAX((uint)(cfg->srcpos.x - cfg->sradius), 0);
            cfg->crop0.y = MAX((uint)(cfg->srcpos.y - cfg->sradius), 0);
            cfg->crop0.z = MAX((uint)(cfg->srcpos.z - cfg->sradius), 0);
            cfg->crop1.x = MIN((uint)(cfg->srcpos.x + cfg->sradius), cfg->dim.x - 1);
            cfg->crop1.y = MIN((uint)(cfg->srcpos.y + cfg->sradius), cfg->dim.y - 1);
            cfg->crop1.z = MIN((uint)(cfg->srcpos.z + cfg->sradius), cfg->dim.z - 1);
        } else if (cfg->sradius == 0.f) {
            memset(&(cfg->crop0), 0, sizeof(uint3));
            memset(&(cfg->crop1), 0, sizeof(uint3));
        } else if (!cfg->issrcfrom0) {
            /* if -R is followed by a negative radius, mcx uses crop0/crop1 to set the cachebox */
            cfg->crop0.x--;
            cfg->crop0.y--;
            cfg->crop0.z--;  /*convert to C index*/
            cfg->crop1.x--;
            cfg->crop1.y--;
            cfg->crop1.z--;
        }
    }

    if (Optode) {
        const jdata* src = J.obj(Optode, "Source", "Optode.Source");

        if (src) {
            const jdata* subitem = J.obj(src, "Pos", "Optode.Source.Pos");

            if (subitem && subitem->is_array() && !(subitem->size() > 0 && (*subitem)[0].is_array())) {
                cfg->extrasrclen = 0;  /* a single source; an Nsrc-row Pos must match the existing extra sources */
            }

            mcx_readsourcefield(subitem, cfg, "Optode.Source.Pos", 3, &cfg->srcpos, offsetof(ExtraSrc, srcpos), true);

            if (J.obj(src, "Weight", "Optode.Source.Weight")) {
                cfg->srcpos.w = J.num(src, "Weight", "Optode.Source.Weight", cfg->srcpos.w);
            }

            mcx_readsourcefield(J.obj(src, "Dir", "Optode.Source.Dir"), cfg, "Optode.Source.Dir", 3, &cfg->srcdir, offsetof(ExtraSrc, srcdir), false);

            subitem = J.obj(src, "IQUV", "Optode.Source.IQUV");

            if (subitem) {
                mcx_json_needrow(subitem, 4, "Optode.Source.IQUV");
                mcx_readrow(subitem, &cfg->srciquv);
            }

            if (!cfg->issrcfrom0) {
                cfg->srcpos.x--;
                cfg->srcpos.y--;
                cfg->srcpos.z--; /*convert to C index, grid center*/
            }

            if (J.obj(src, "Type", "Optode.Source.Type")) {
                cfg->srctype = mcx_keylookup((char*)J.needstr(src, "Type", "Optode.Source.Type", "pencil"), srctypeid);
            }

            mcx_readsourcefield(J.obj(src, "Param1", "Optode.Source.Param1"), cfg, "Optode.Source.Param1", 1, &cfg->srcparam1, offsetof(ExtraSrc, srcparam1), false);
            mcx_readsourcefield(J.obj(src, "Param2", "Optode.Source.Param2"), cfg, "Optode.Source.Param2", 1, &cfg->srcparam2, offsetof(ExtraSrc, srcparam2), false);

            if (J.obj(src, "Frequency", "Optode.Source.Frequency")) {
                cfg->omega = J.num(src, "Frequency", "Optode.Source.Frequency", 0.f) * TWO_PI;
            }

            if (J.obj(src, "WaveLength", "Optode.Source.WaveLength")) {
                cfg->lambda = J.num(src, "WaveLength", "Optode.Source.WaveLength", 0.f);
            }

            if (J.obj(src, "SrcNum", "Optode.Source.SrcNum")) {
                cfg->srcnum = J.inum(src, "SrcNum", "Optode.Source.SrcNum", cfg->srcnum);

                /* read as an int into an unsigned count: nought or less sized the
                   normalization and output arrays at nothing, or wrapped around */
                if (J.num(src, "SrcNum", "Optode.Source.SrcNum", 1) < 1 || cfg->srcnum > 1000000) {
                    MCX_ERROR(-1, "Optode.Source.SrcNum (the number of patterns) must be between 1 and 1000000");
                }
            }

            if (J.obj(src, "ID", "Optode.Source.ID")) {
                cfg->srcid = J.inum(src, "ID", "Optode.Source.ID", cfg->srcid);
            }

            size_t patlen = 0; /* elements of the pattern read below */
            subitem = J.obj(src, "Pattern", "Optode.Source.Pattern");

            /* a JData-annotated pattern array, as written by --dumpjson */
            if (subitem && (subitem->is_ndarray() || J.obj(subitem, "_ArrayZipData_", "Optode.Source.Pattern._ArrayZipData_")
                            || mcxj::find(subitem, "_ArrayData_"))) {
                int ndim;
                uint dims[3] = {1, 1, 1};
                std::string type;

                mcx_jdecode(subitem, (void**)&cfg->srcpattern, &ndim, dims, 3, type, cfg, 0);

                if (type != "single") {
                    free(cfg->srcpattern);
                    cfg->srcpattern = NULL;
                    MCX_ERROR(-1, "Optode.Source.Pattern JData-annotated array must be in the 'single' format");
                }

                patlen = (size_t)dims[0] * dims[1] * dims[2];

                if (ndim == 3 && dims[2] > 1 && dims[0] > 1 && cfg->srctype == MCX_SRC_PATTERN) { /* a 3-D pattern3d array is a single pattern */
                    cfg->srcnum = dims[0];
                }

                /* the JData array is row-major, the source patterns are used in column-major order */
                mcx_convertrow2col((unsigned int*)cfg->srcpattern, (uint3*)dims);

                subitem = NULL;
            }

            if (subitem) {
                int nx = J.inum(subitem, "Nx", "Optode.Source.Pattern.Nx", 0);
                int ny = J.inum(subitem, "Ny", "Optode.Source.Pattern.Ny", 0);
                int nz = J.inum(subitem, "Nz", "Optode.Source.Pattern.Nz", 1);

                if (nx > 0 && ny > 0) {
                    const jdata* pat = J.obj(subitem, "Data", "Optode.Source.Pattern.Data");
                    size_t total = (size_t)nx * ny * nz * cfg->srcnum;

                    if (mcxj::isarray(pat) && mcxj::len(pat) > 0) {
                        if (cfg->srcpattern) {
                            free(cfg->srcpattern);
                        }

                        size_t n = pat->is_ndarray() ? (size_t)pat->nd().numel() : pat->size();
                        cfg->srcpattern = (float*)calloc(total, sizeof(float));
                        patlen = total;

                        if (n < total) {
                            MCX_ERROR(-1, "Incomplete pattern data");
                        }

                        for (size_t k = 0; k < total; k++) {
                            cfg->srcpattern[k] = mcxj::at(pat, k);
                        }
                    } else if (mcxj::str(pat)) {
                        FILE* fid = fopen(mcxj::str(pat), "rb");

                        if (fid != NULL) {
                            if (cfg->srcpattern) {
                                free(cfg->srcpattern);
                            }

                            cfg->srcpattern = (float*)calloc(total, sizeof(float));
                            patlen = total;

                            if (fread((void*)cfg->srcpattern, sizeof(float), total, fid) != total) {
                                fclose(fid);
                                MCX_ERROR(-2, "srcpattern file size does not match the specified data size");
                            }

                            fclose(fid);
                        }
                    }
                }
            }

            /* the device copy of the pattern has the size that Param1/Param2 and SrcNum give */
            if (patlen > 0 && (cfg->srctype == MCX_SRC_PATTERN || cfg->srctype == MCX_SRC_PATTERN3D)) {
                double need = (cfg->srctype == MCX_SRC_PATTERN) ? (double)cfg->srcparam1.w * cfg->srcparam2.w :
                              (double)cfg->srcparam1.x * cfg->srcparam1.y * cfg->srcparam1.z;

                if (need * cfg->srcnum > patlen) {
                    MCX_ERROR(-1, "Optode.Source.Pattern has fewer elements than Param1/Param2 and SrcNum require");
                }
            }

            subitem = J.obj(src, "AngleInverseCDF", "Optode.Source.AngleInverseCDF");

            if (!subitem && Domain) { /* older mcx2json/pmcx versions saved it in Domain */
                subitem = J.obj(Domain, "AngleInverseCDF", "Domain.AngleInverseCDF");
            }

            if (subitem) {
                int nangle = (int)mcxj::len(subitem);

                if (cfg->angleinvcdf) {
                    free(cfg->angleinvcdf);
                }

                cfg->nangle = nangle;
                cfg->angleinvcdf = (float*)calloc(cfg->nangle > 0 ? cfg->nangle : 1, sizeof(float));

                for (i = 0; i < (unsigned int)nangle; i++) {
                    cfg->angleinvcdf[i] = mcxj::at(subitem, i);

                    if ((i > 0 && cfg->angleinvcdf[i] < cfg->angleinvcdf[i - 1]) || cfg->angleinvcdf[i] > 1.f || cfg->angleinvcdf[i] < 0.f) {
                        MCX_ERROR(-1, "Optode.Source.AngleInverseCDF contains invalid data; it must be a monotonically increasing vector with all values between 0 and 1");
                    }
                }
            }
        }

        const jdata* dets = J.obj(Optode, "Detector", "Optode.Detector");

        if (dets && mcxj::len(dets) > 0 && dets->is_array()) {
            cfg->detnum = (unsigned int)dets->size();
            cfg->detpos = (float4*)calloc(cfg->detnum, sizeof(float4));

            for (i = 0; i < cfg->detnum; i++) {
                const jdata* det = &(*dets)[i];
                const jdata* pos = det, *rad = NULL, *dir = NULL;

                if (det->is_object()) { /* {"Pos":[..],"R":r,"Dir":[..]}; may carry more than 2 fields */
                    pos = J.obj(det, "Pos", "Optode.Detector.Pos");
                    rad = J.obj(det, "R", "Optode.Detector.R");
                    dir = J.obj(det, "Dir", "Optode.Detector.Dir");
                } else if (mcxj::len(det) >= 4) { /* [x, y, z, r] */
                    cfg->detpos[i].w = mcxj::at(det, 3);
                }

                if (pos) {
                    mcx_json_needrow(pos, 3, "Optode.Detector.Pos");
                    cfg->detpos[i].x = mcxj::at(pos, 0);
                    cfg->detpos[i].y = mcxj::at(pos, 1);
                    cfg->detpos[i].z = mcxj::at(pos, 2);
                }

                if (rad) {
                    cfg->detpos[i].w = mcxj::num(rad);
                }

                if (mcxj::isarray(dir)) {
                    if (cfg->detdir == NULL) {
                        cfg->detdir = (float4*)calloc(cfg->detnum, sizeof(float4));
                    }

                    mcx_json_needrow(dir, 3, "Optode.Detector.Dir");
                    cfg->detdir[i].x = mcxj::at(dir, 0);
                    cfg->detdir[i].y = mcxj::at(dir, 1);
                    cfg->detdir[i].z = mcxj::at(dir, 2);
                    cfg->detdir[i].w = (mcxj::len(dir) > 3) ? mcxj::at(dir, 3) : 0.f;
                }

                if (!cfg->issrcfrom0) {
                    cfg->detpos[i].x--;
                    cfg->detpos[i].y--;
                    cfg->detpos[i].z--;  /*convert to C index*/
                }
            }
        }

        /* adjoint Jacobian channels: [[srcid,detid,...],...], 1-based; extra columns are ignored */
        dets = J.obj(Optode, "SDMap", "Optode.SDMap");

        if (dets) {
            if (!dets->is_array() || dets->size() == 0) {
                MCX_ERROR(-1, "Optode.SDMap must be a non-empty array of [srcid, detid] arrays");
            }

            if (cfg->sdmap) {
                free(cfg->sdmap);
            }

            cfg->sdmaplen = (unsigned int)dets->size();
            cfg->sdmap = (unsigned int*)malloc(sizeof(unsigned int) * 2 * cfg->sdmaplen);

            for (i = 0; i < cfg->sdmaplen; i++) {
                const jdata* row = &(*dets)[i];
                mcx_json_needrow(row, 2, "each row of Optode.SDMap");

                if (mcxj::at(row, 0) < 1 || mcxj::at(row, 1) < 1) {
                    MCX_ERROR(-1, "Optode.SDMap source and detector indices start from 1");
                }

                cfg->sdmap[i << 1] = (unsigned int)mcxj::at(row, 0) - 1;
                cfg->sdmap[(i << 1) + 1] = (unsigned int)mcxj::at(row, 1) - 1;
            }
        }
    }

    if (cfg->medianum + cfg->detnum + (cfg->extrasrclen << 2) > MAX_PROP_AND_DETECTORS) {
        MCX_ERROR(-4, "input media types plus detector number plus additional sources exceeds the maximum total (4000)");
    }

    if (Session) {
        char val[2] = {'\0'};

        if (!flagset['E']) {
            cfg->seed = J.inum(Session, "RNGSeed", "Session.RNGSeed", -1);
        }

        if (!flagset['n']) {
            cfg->nphoton = J.num(Session, "Photons", "Session.Photons", 0);
        }

        if (!flagset['H']) {
            cfg->maxdetphoton = J.num(Session, "MaxDetPhoton", "Session.MaxDetPhoton", cfg->maxdetphoton);
        }

        if (cfg->session[0] == '\0') {
            strncpy(cfg->session, J.needstr(Session, "ID", "Session.ID", "default"), MAX_SESSION_LENGTH - 1);
        }

        if (cfg->rootpath[0] == '\0') {
            strncpy(cfg->rootpath, J.needstr(Session, "RootPath", "Session.RootPath", ""), MAX_PATH_LENGTH - 1);
        }

        if (!flagset['B']) {
            const char* bc = J.str(Session, "BCFlags", "Session.BCFlags", NULL);

            if (bc) {
                strncpy(cfg->bc, bc, 12);
            }
        }

        /* the flags are numbers or booleans */
        struct {
            char flag;
            const char* id, *idfull;
            char* field;
        } flags[] = {{'b', "DoMismatch", "Session.DoMismatch", &cfg->isreflect}, {'S', "DoSaveVolume", "Session.DoSaveVolume", &cfg->issave2pt},
            {'U', "DoNormalize", "Session.DoNormalize", &cfg->isnormalized}, {'d', "DoPartialPath", "Session.DoPartialPath", &cfg->issavedet},
            {'X', "DoSaveRef", "Session.DoSaveRef", &cfg->issaveref}, {'x', "DoSaveExit", "Session.DoSaveExit", &cfg->issaveexit},
            {'q', "DoSaveSeed", "Session.DoSaveSeed", &cfg->issaveseed}, {'A', "DoAutoThread", "Session.DoAutoThread", &cfg->autopilot},
            {'m', "DoDCS", "Session.DoDCS", &cfg->ismomentum}, {'V', "DoSpecular", "Session.DoSpecular", &cfg->isspecular}
        };

        for (size_t k = 0; k < sizeof(flags) / sizeof(flags[0]); k++) {
            if (!flagset[(int)flags[k].flag]) {
                *flags[k].field = J.inum(Session, flags[k].id, flags[k].idfull, *flags[k].field);
            }
        }

        if (!flagset['D']) {
            const jdata* v = J.obj(Session, "DebugFlag", "Session.DebugFlag");
            cfg->debuglevel = (v && !v->is_string()) ? mcxj::inum(v) : mcx_parsedebugopt((char*)(v ? mcxj::str(v) : ""), debugflag);
        }

        if (!flagset['w']) {
            const jdata* v = J.obj(Session, "SaveDataMask", "Session.SaveDataMask");
            cfg->savedetflag = (v && !v->is_string()) ? mcxj::inum(v) : mcx_parsedebugopt((char*)(v ? mcxj::str(v) : "DP"), saveflag);
        }

        if (!flagset['F']) {
            cfg->outputformat = mcx_keylookup((char*)J.needstr(Session, "OutputFormat", "Session.OutputFormat", "jnii"), outputformat);
        }

        if (cfg->outputformat < 0) {
            MCX_ERROR(-2, "the specified output format is not recognized");
        }

        {
            /* the letter of mcx -O, or the name mcxlab/pmcx use for it ("flux", "adjoint_mus", ...) */
            const char* typenames[] = {"flux", "fluence", "energy", "jacobian", "nscat", "wl", "wp", "wm", "rf", "length", "rfmus", "wltof", "wptof",
                                       "adjoint", "adjoint_dcoeff", "adjoint_mus", "adjoint_musp", "adjoint_mua_d", "adjoint_mua_musp", ""
                                      };
            const char typeletters[] = "xfejpjpmrlstbaduvwq";
            const jdata* otype = J.obj(Session, "OutputType", "Session.OutputType");
            /* an index until the command line is parsed, a letter after a first load */
            char curtype[2] = {((size_t)cfg->outputtype < strlen(outputtype)) ? outputtype[(int)cfg->outputtype] : (char)cfg->outputtype, '\0'};
            const char* typestr = (otype == NULL) ? curtype : mcxj::str(otype);

            if (typestr == NULL) {
                MCX_ERROR(-2, "Session.OutputType must be a string");
            }

            if (strlen(typestr) > 1) {
                int typeidx = mcx_keylookup((char*)typestr, typenames);

                if (typeidx < 0) {
                    MCX_ERROR(-2, "the specified output data type is not recognized");
                }

                val[0] = typeletters[typeidx];
            } else {
                strncpy(val, typestr, 1);
            }
        }

        if (mcx_lookupindex(val, outputtype)) {
            MCX_ERROR(-2, "the specified output data type is not recognized");
        }

        if (!flagset['O']) {
            cfg->outputtype = val[0];
        }

        if (!flagset['e']) {
            cfg->minenergy = J.num(Session, "MinEnergy", "Session.MinEnergy", cfg->minenergy);
        }

        /* the compression of saved arrays (-Z) and its JData settings (--jdata) */
        if (!flagset['Z'] && J.obj(Session, "ZipType", "Session.ZipType")) {
            int zipid = mcx_keylookup((char*)J.needstr(Session, "ZipType", "Session.ZipType", "zlib"), zipformat);

            if (zipid < 0 || !mcx_hascodec(zipformat[zipid])) {
                MCX_ERROR(-2, "Session.ZipType names a compression method this mcx does not have");
            }

            cfg->zipid = zipid;
        }

        mcx_loadjdataopt(J.obj(Session, "JData", "Session.JData"), cfg);
    }

    if (Forward) {
        uint gates;
        /* missing keys keep the current values, so that a partial --json fragment does not reset them */
        cfg->tstart = J.num(Forward, "T0", "Forward.T0", cfg->tstart);
        cfg->tend  = J.num(Forward, "T1", "Forward.T1", cfg->tend);
        cfg->tstep = J.num(Forward, "Dt", "Forward.Dt", cfg->tstep);

        if (cfg->tstart > cfg->tend || !(cfg->tstep > 0.f)) {
            MCX_ERROR(-9, "incorrect time gate settings");
        }

        if (!((cfg->tend - cfg->tstart) / cfg->tstep < 1e6)) {
            MCX_ERROR(-9, "too many time gates: (T1-T0)/Dt must be below one million");
        }

        gates = (uint)((cfg->tend - cfg->tstart) / cfg->tstep + 0.5);

        if (cfg->maxgate == 0) {
            cfg->maxgate = gates;
        } else if (cfg->maxgate > gates) {
            cfg->maxgate = gates;
        }
    }

    /* a JData volume in Shapes ({"_ArraySize_":...}), or a typed array in a binary input */
    bool isvolarray = Shapes && (Shapes->is_ndarray() || J.obj(Shapes, "_ArraySize_", "Volume._ArraySize_"));
    bool isfragment = (cfg->extrajson && cfg->extrajson[0] == '_');

    if (filename[0] == '\0') {
        if (Shapes) {
            if ((!isvolarray && !cfg->shapedata) || isfragment) {
                if (cfg->shapedata) {
                    free(cfg->shapedata);
                }

                cfg->shapedata = strdup(Shapes->dump(-1).c_str());
            }

            if (isvolarray) {
                int ndim;
                uint dims[4] = {1, 1, 1, 1};
                std::string type;
                char* buf = NULL;

                if (mcx_jdecode(Shapes, (void**)&buf, &ndim, dims, 4, type, cfg, 1) == 0) {
                    memcpy(&(cfg->dim.x), dims, sizeof(uint) * 3);
                    mcx_loadvolume(buf, cfg, 1);
                }

                if (buf) {
                    free(buf);
                }
            } else {
                Grid3D grid = {&(cfg->vol), &(cfg->dim), {1.f, 1.f, 1.f}, cfg->isrowmajor};

                if (cfg->issrcfrom0) {
                    grid.orig.x = 0.f;
                    grid.orig.y = 0.f;
                    grid.orig.z = 0.f;
                }

                int status = mcx_parse_jsonshapes(*root, &grid);

                if (status) {
                    MCX_ERROR(status, mcx_last_shapeerror());
                }

                /* shapes give one 32-bit label per voxel; the two formats that
                   store two words per voxel would have the kernel read a
                   volume twice the size of the one rasterized */
                if (cfg->mediabyte == MEDIA_2LABEL_SPLIT || cfg->mediabyte == MEDIA_ASGN_F2H) {
                    MCX_ERROR(-1, "Domain.MediaFormat asgn_float and svmc need a volume array or file; Shapes give one label per voxel");
                }
            }
        } else if (!isfragment) {
            MCX_ERROR(-1, "You must either define Domain.VolumeFile, or define a Shapes section");
        }
    } else if (Shapes) {
        /* shape objects next to Domain.VolumeFile (mcx2json writes them for cfg.vol plus cfg.shapes)
           are rasterized over the loaded volume, the same way as -P/--shapes */
        if (isvolarray || cfg->shapedata) {
            MCX_ERROR(-1, "You can not specify both Domain.VolumeFile and Shapes sections");
        }

        jdata shaperoot = jdata::object();
        shaperoot["Shapes"] = *Shapes;
        cfg->shapedata = strdup(shaperoot.dump(-1).c_str());
    }

    {   /* mcx prepares the domain after a --json fragment too (it keeps the volume it has) */
        mcx_prepdomain(filename, cfg);
        cfg->his.maxmedia = cfg->medianum - 1; /*skip media 0*/
        cfg->his.detnum = cfg->detnum;
        cfg->his.srcnum = cfg->srcnum;
        cfg->his.savedetflag = cfg->savedetflag;
        cfg->his.totalsource = ((cfg->srcid <= 0) ? cfg->extrasrclen + 1 : 1);
    }

    return 0;
}

} // namespace

/** @brief Parse JSON text; NULL if it is not valid (no message). Release it with mcx_jsonfree */

void* mcx_jsonparse(const char* text) {
    return text ? mcx_jparse(text, false) : NULL;
}

void mcx_jsonfree(void* root) {
    delete (jdata*)root;
}

/** @brief Read the settings of a parsed JSON input (mcx_jsonparse) into cfg */

int mcx_loadjson(void* root, Config* cfg) {
    return root ? mcx_loadjson_doc(*(const jdata*)root, cfg) : 1;
}

/** @brief Parse a JSON input text and read its settings; an invalid text is an error, with the text around it printed */

int mcx_parsejson(char* json, Config* cfg) {
    jdata* root = mcx_jparse(json, true);

    if (root == NULL) {
        MCX_ERROR(-9, "invalid JSON input file");
        return 1;
    }

    try {
        mcx_loadjson_doc(*root, cfg);
    } catch (const jdai::Error& e) {
        delete root;
        MCX_ERROR(-9, e.what());
    }

    delete root;
    return 0;
}

/** @brief Read the --jdata settings, "key=value[,key=value...]"; returns 0, or -1 for an unknown key */

int mcx_parsejdataopt(const char* opt, Config* cfg) {
    std::string s(opt ? opt : "");
    size_t p = 0;

    while (p < s.size()) {
        size_t e = s.find(',', p);
        std::string kv = s.substr(p, e == std::string::npos ? std::string::npos : e - p);
        size_t eq = kv.find('=');

        if (!kv.empty()) {
            if (eq == std::string::npos || mcx_setjdataopt(cfg, kv.substr(0, eq), kv.substr(eq + 1))) {
                return -1;
            }
        }

        if (e == std::string::npos) {
            break;
        }

        p = e + 1;
    }

    return 0;
}

/** @brief Whether this build has a compression method (zlib, gzip, base64, lz4, lz4hc; not lzma or lzip) */

int mcx_hascodec(const char* name) {
    return name && jdai::codec::has_method(name);
}

/** @brief List the documents of a NeuroJSON.io reply ({"docs":[...]} or {"rows":[...]}); returns their number */

int mcx_printnetlist(const char* jbuf) {
    jdata* root = jbuf ? mcx_jparse(jbuf, false) : NULL;
    const jdata* docs = root ? mcxj::find(root, "docs") : NULL;

    if (docs == NULL && root) {
        docs = mcxj::find(root, "rows");
    }

    if (docs == NULL || !docs->is_array()) {
        delete root;
        MCX_ERROR(-1, jbuf ? jbuf : "no reply from NeuroJSON.io");
        return 0;
    }

    int doclen = (int)docs->size();
    printf("Downloading %d simulations from NeuroJSON.io (https://neurojson.org/db/mcx)\n", doclen - 1);

    for (int j = 0; j < doclen; j++) {
        const jdata* doc = &(*docs)[j];
        const char* docid = mcxj::str(mcxj::find(doc, "_id"));

        if (docid == NULL) {
            docid = mcxj::str(mcxj::find(doc, "id"));
        }

        if (docid && docid[0] != '_' && docid[0] != '.') {
            printf("\t%s\n", docid);
        }
    }

    delete root;
    return doclen;
}

/*==============================================================================
  Output: JNIfTI volumes, detected photons, --dumpjson
==============================================================================*/

namespace {

const char* mcx_outputdesc(int type) {
    static const char* typestr[] = {
        "MCX volumetric output: Fluence rate (W/mm^2)",
        "MCX volumetric output: Fluence (J/mm^2)",
        "MCX volumetric output: Voxel-wise energy deposit (J)",
        "MCX volumetric output: Jacobian for mua (J/mm)",
        "MCX volumetric output: Scattering count",
        "MCX volumetric output: Partial momentum transfer",
        "MCX volumetric output: Frequency-domain (RF) output, real and imaginary parts",
        "MCX volumetric output: Total path length (mm)",
        "MCX volumetric output: RF Jacobian for mus, real and imaginary parts",
        "MCX volumetric output: Weighted time-of-flight x path length",
        "MCX volumetric output: Weighted time-of-flight x scattering count",
        "MCX volumetric output: Adjoint Jacobian for mua",
        "MCX volumetric output: Adjoint Jacobian for the diffusion coefficient D",
        "MCX volumetric output: Adjoint Jacobian for mus",
        "MCX volumetric output: Adjoint Jacobian for mus'",
        "MCX volumetric output: Adjoint Jacobians for mua and D",
        "MCX volumetric output: Adjoint Jacobians for mua and mus'"
    };

    if (type < 0 || type >= (int)(sizeof(typestr) / sizeof(typestr[0]))) {
        return "MCX volumetric output";
    }

    return typestr[type];
}

/** a JNIfTI document of a volume: _DataInfo_, NIFTIHeader and NIFTIData */
void mcx_savejnifti(float* vol, int ndim, uint* dims, float* voxelsize, char* name, int isfloat, int iscol, int isbjd, Config* cfg,
                    const char* codec = NULL) {
    char fname[MAX_FULL_PATH] = {'\0'};
    std::vector<uint64_t> shape(dims, dims + ndim);
    size_t rawbytes = sizeof(float);
    jdata root = jdata::object(), info = jdata::object(), hdr = jdata::object();

    for (int i = 0; i < ndim; i++) {
        rawbytes *= dims[i];
    }

    info["JNIFTIVersion"] = "0.5";
    info["Comment"] = "Created by MCX (https://mcx.space)";
    info["AnnotationFormat"] = "https://neurojson.org/jnifti/draft1";
    info["SerialFormat"] = isbjd ? "https://neurojson.org/bjdata/draft4" : "https://json.org";
    info["Parser"] = jdata::object();
    info["Parser"]["Python"] = mcx_strlist({"https://neurojson.org/download/pyjdata", "https://neurojson.org/download/pybjdata"});
    info["Parser"]["MATLAB"] = mcx_strlist({"https://neurojson.org/download/jnifty", "https://neurojson.org/download/jsonlab"});
    info["Parser"]["JavaScript"] = mcx_strlist({"https://www.npmjs.com/package/jda", "https://www.npmjs.com/package/bjd"});
    info["Parser"]["CPP"] = "https://github.com/NeuroJSON/jdai";
    info["Parser"]["C"] = "https://github.com/NeuroJSON/jdai";

    hdr["NIIHeaderSize"] = (uint16_t)348;
    hdr["Dim"] = mcx_intlist(dims, ndim);
    hdr["Param1"] = (uint8_t)0;
    hdr["Param2"] = (uint8_t)0;
    hdr["Param3"] = (uint8_t)0;
    hdr["Intent"] = (uint8_t)0;
    hdr["DataType"] = isfloat ? "single" : "uint32";
    hdr["BitDepth"] = (uint8_t)32;
    hdr["FirstSliceID"] = (uint8_t)0;
    hdr["VoxelSize"] = mcx_floatlist(voxelsize, ndim);
    hdr["Orientation"] = jdata::object();
    hdr["Orientation"]["x"] = "r";
    hdr["Orientation"]["y"] = "a";
    hdr["Orientation"]["z"] = "s";
    hdr["ScaleSlope"] = (uint8_t)1;
    hdr["ScaleOffset"] = (uint8_t)0;
    hdr["LastSliceID"] = (uint32_t)cfg->maxgate;
    hdr["SliceType"] = (uint8_t)1;
    hdr["Unit"] = jdata::object();
    hdr["Unit"]["L"] = "mm";
    hdr["Unit"]["T"] = "s";
    hdr["MaxIntensity"] = (uint32_t)1;
    hdr["MinIntensity"] = (uint32_t)0;
    hdr["SliceTime"] = (uint8_t)0;
    hdr["TimeOffset"] = (uint8_t)0;
    hdr["Description"] = mcx_outputdesc(cfg->outputtype);
    hdr["AuxFile"] = "";
    hdr["QForm"] = (uint8_t)0;
    hdr["SForm"] = (uint8_t)1;
    hdr["Quatern"] = jdata::object();
    hdr["Quatern"]["b"] = (uint8_t)0;
    hdr["Quatern"]["c"] = (uint8_t)0;
    hdr["Quatern"]["d"] = (uint8_t)0;
    hdr["QuaternOffset"] = jdata::object();
    hdr["QuaternOffset"]["x"] = (uint8_t)0;
    hdr["QuaternOffset"]["y"] = (uint8_t)0;
    hdr["QuaternOffset"]["z"] = (uint8_t)0;
    {
        int affine[] = {0, 0, 1, 0, 0, 0};
        jdata aff = jdata::array();
        aff.push_back(mcx_intlist(affine + 2, 4));
        aff.push_back(mcx_intlist(affine + 1, 4));
        aff.push_back(mcx_intlist(affine, 4));
        hdr["Affine"] = aff;
    }
    hdr["Name"] = cfg->session;
    hdr["NIIFormat"] = "jnifti";

    root["_DataInfo_"] = info;
    root["NIFTIHeader"] = hdr;

    /* the volume, in its column-major memory (_ArrayOrder_ "c") unless iscol is 0 */
    root["NIFTIData"] = mcx_ndarray(vol, isfloat ? jdai::DType::Single : jdai::DType::UInt32, shape, iscol != 0);

    snprintf(fname, MAX_FULL_PATH, "%s.%s", name, isbjd ? "bnii" : "jnii");
    neurojson::SaveOptions o = mcx_saveopt(cfg, isbjd != 0, codec == NULL);

    if (codec) { /* a label volume: the codec of the volume as one payload */
        o.jdata.compression = codec;
        o.jdata.shuffle = 0;
        o.jdata.level = 0;
    }

    mcx_jsave(root, fname, o, false, rawbytes, cfg);
}

/** the detected photon (or trajectory) document of the .jdt/.jdb files */
void mcx_savedetfile(float* ppath, void* seeds, uint count, int doappend, int isbjd, Config* cfg) {
    char fhistory[MAX_FULL_PATH];
    int col = 0;
    size_t rawbytes = 0;
    std::vector<std::vector<uint32_t> > keep; /* the buffers the arrays point to, alive until saved */
    jdata root = jdata::object(), obj = jdata::object(), hdr = jdata::object();

    hdr["Version"] = (uint32_t)cfg->his.version;
    hdr["MediaNum"] = (uint32_t)cfg->his.maxmedia;
    hdr["DetNum"] = (uint32_t)cfg->his.detnum;
    hdr["ColumnNum"] = (uint32_t)cfg->his.colcount;
    hdr["TotalPhoton"] = (uint32_t)cfg->his.totalphoton;
    hdr["DetectedPhoton"] = (uint32_t)count;
    hdr["SavedPhoton"] = (uint32_t)cfg->his.savedphoton;
    hdr["LengthUnit"] = (float)cfg->his.unitinmm;
    hdr["SeedByte"] = (uint32_t)cfg->his.seedbyte;
    hdr["Normalizer"] = (float)cfg->his.normalizer;
    hdr["Repeat"] = (int32_t)cfg->his.respin;
    hdr["SrcNum"] = (uint32_t)cfg->his.srcnum;
    hdr["SaveDetFlag"] = (uint32_t)cfg->his.savedetflag;
    hdr["TotalSource"] = (uint32_t)cfg->his.totalsource;

    jdata media = jdata::array();

    for (unsigned int i = 0; i < cfg->medianum; i++) {
        jdata m = jdata::object();
        m["mua"] = (float)(cfg->prop[i].mua / cfg->unitinmm);
        m["mus"] = (float)(cfg->prop[i].mus / cfg->unitinmm);
        m["g"] = (float)cfg->prop[i].g;
        m["n"] = (float)cfg->prop[i].n;
        media.push_back(m);
    }

    hdr["Media"] = media;
    obj["Info"] = hdr;

    /* one column group of the records as a count x ncol array; uint32 columns hold
       float-converted integers, except nscat, which the kernel stores as raw uint bits */
    auto addcolumns = [&](jdata & dat, const char* dname, int ncol, bool isuint, bool rawbits, bool splitsrc) {
        keep.push_back(std::vector<uint32_t>((size_t)count * ncol));
        uint32_t* buf = keep.back().data();

        for (uint i = 0; i < count; i++)
            for (int j = 0; j < ncol; j++) {
                float v = ppath[(size_t)i * cfg->his.colcount + col + j];

                if (!isuint) {
                    memcpy(buf + (size_t)i * ncol + j, &v, sizeof(float));
                } else if (rawbits) {
                    memcpy(buf + (size_t)i * ncol + j, &v, sizeof(uint32_t));
                } else {
                    buf[(size_t)i * ncol + j] = (uint32_t)v;
                }
            }

        std::vector<uint64_t> dims = {count, (uint64_t)ncol};

        if (splitsrc) { /* srcid is packed in the upper 16 bits of detid */
            keep.push_back(std::vector<uint32_t>((size_t)count * ncol));
            uint32_t* srcid = keep.back().data();

            for (size_t k = 0; k < (size_t)count * ncol; k++) {
                srcid[k] = buf[k] >> 16;
                buf[k] &= 0xFFFF;
            }

            dat["srcid"] = mcx_ndarray(srcid, jdai::DType::UInt32, dims, false);
            rawbytes += (size_t)count * ncol * 4;
        }

        dat[dname] = mcx_ndarray(buf, isuint ? jdai::DType::UInt32 : jdai::DType::Single, dims, false);
        rawbytes += (size_t)count * ncol * 4;
        col += ncol;
    };

    bool istraj = (cfg->his.detected == 0 && cfg->his.savedphoton);
    jdata dat = jdata::object();

    if (istraj) {
        const int colnum[] = {1, 3, 1, 1, 4};
        const bool isuint[] = {true, false, false, true, false};
        const char* dname[] = {"photonid", "p", "w0", "srcid", "iquv"};
        /* srcid is always written (the released layout); iquv only exists when
           istrajstokes extends each record to MCX_DEBUG_REC_LEN + 4 floats */
        int activecol = 5 - (cfg->his.colcount < MCX_DEBUG_REC_LEN + 4);

        /* the kernel stores photonid and srcid as integer bits in the float records */
        for (int id = 0; id < activecol; id++) {
            addcolumns(dat, dname[id], colnum[id], isuint[id], true, false);
        }
    } else {
        const int colnum[] = {1, (int)cfg->his.maxmedia, (int)cfg->his.maxmedia, (int)cfg->his.maxmedia, 3, 3, 1, 4};
        const bool isuint[] = {true, true, false, false, false, false, false, false};
        const char* dname[] = {"detid", "nscat", "ppath", "mom", "p", "v", "w0", "s"};

        for (int id = 0; id < 8; id++) {
            if ((cfg->savedetflag >> id) & 0x1) {
                addcolumns(dat, dname[id], colnum[id], isuint[id], id == 1, (cfg->his.totalsource > 1) && id == 0);
            }
        }
    }

    if (cfg->issaveseed && seeds != NULL) {
        dat["seed"] = mcx_ndarray(seeds, jdai::DType::UInt8, {count, (uint64_t)cfg->his.seedbyte}, false);
        rawbytes += (size_t)count * cfg->his.seedbyte;
    }

    obj[istraj ? "Trajectory" : "PhotonData"] = dat;
    root["MCXData"] = obj;

    const char* tag = istraj ? "traj" : "detp";
    const char* ext = isbjd ? "jdb" : "jdt";

    if (cfg->rootpath[0]) {
        snprintf(fhistory, MAX_FULL_PATH, "%s%c%s_%s.%s", cfg->rootpath, pathsep, cfg->session, tag, ext);
    } else {
        snprintf(fhistory, MAX_FULL_PATH, "%s_%s.%s", cfg->session, tag, ext);
    }

    mcx_jsave(root, fhistory, mcx_saveopt(cfg, isbjd != 0, false), doappend != 0, rawbytes, cfg);
}

/** Dir: three numbers and the focal length, written as "_NaN_" or "_Inf_" when not finite */
jdata mcx_dirtojson(const float* dir) {
    jdata arr = mcx_floatlist(dir, 3);

    if (isnan(dir[3])) {
        arr.push_back("_NaN_");
    } else if (isinf(dir[3])) {
        arr.push_back(dir[3] > 0.f ? "_Inf_" : "-_Inf_");
    } else {
        arr.push_back(dir[3]);
    }

    return arr;
}

} // namespace

void mcx_savejnii(float* vol, int ndim, uint* dims, float* voxelsize, char* name, int isfloat, int iscol, Config* cfg) {
    mcx_savejnifti(vol, ndim, dims, voxelsize, name, isfloat, iscol, 0, cfg);
}

void mcx_savebnii(float* vol, int ndim, uint* dims, float* voxelsize, char* name, int isfloat, int iscol, Config* cfg) {
    mcx_savejnifti(vol, ndim, dims, voxelsize, name, isfloat, iscol, 1, cfg);
}

/**
 * @brief Save a label volume (the --dumpmask output, labels with the detector flags) as JNIfTI;
 *        compressed with slabelac, the codec for label volumes, unless -Z gives another one
 */

void mcx_savelabelvol(uint* vol, uint* dims, float* voxelsize, char* name, int isbjd, Config* cfg) {
    mcx_savejnifti((float*)vol, 3, dims, voxelsize, name, 0, 0, isbjd, cfg, flagset['Z'] ? NULL : "slabelac");
}

void mcx_savejdet(float* ppath, void* seeds, uint count, int doappend, Config* cfg) {
    mcx_savedetfile(ppath, seeds, count, doappend, 0, cfg);
}

void mcx_savejdb(float* ppath, void* seeds, uint count, int doappend, Config* cfg) {
    mcx_savedetfile(ppath, seeds, count, doappend, 1, cfg);
}

/**
 * @brief Save the simulation settings, with the volume, as a JSON input file (--dumpjson)
 *
 * @param[in] filename: the output file, "-" for the log
 * @param[in] cfg: simulation configuration
 */

void mcx_savejdata(char* filename, Config* cfg) {
    jdata root = jdata::object();
    std::vector<float> fkeep;
    std::vector<uint8_t> bkeep;

    /* the "Session" section */
    {
        jdata obj = jdata::object();
        obj["ID"] = cfg->session;
        obj["Photons"] = (uint64_t)cfg->nphoton;
        obj["RNGSeed"] = (uint32_t)cfg->seed;
        obj["DoMismatch"] = (cfg->isreflect > 1) ? jdata((int)cfg->isreflect) : jdata(cfg->isreflect != 0);
        obj["DoSaveVolume"] = (cfg->issave2pt != 0);
        obj["DoNormalize"] = (cfg->isreflect > 1) ? jdata((int)cfg->isnormalized) : jdata(cfg->isnormalized != 0);
        obj["DoPartialPath"] = (cfg->issavedet != 0);
        obj["DoSaveRef"] = cfg->issaveref ? jdata((int)cfg->issaveref) : jdata(false);
        obj["DoSaveExit"] = (cfg->issaveexit != 0);
        obj["DoSaveSeed"] = (cfg->issaveseed != 0);
        obj["DoAutoThread"] = (cfg->autopilot > 1) ? jdata((int)cfg->autopilot) : jdata(cfg->autopilot != 0);
        obj["DoDCS"] = (cfg->ismomentum != 0);
        obj["DoSpecular"] = (cfg->isspecular != 0);

        if (cfg->rootpath[0] != '\0') {
            obj["RootPath"] = cfg->rootpath;
        }

        obj["DebugFlag"] = (int)cfg->debuglevel;
        obj["SaveDataMask"] = (int)cfg->savedetflag;
        obj["MaxDetPhoton"] = (uint64_t)cfg->maxdetphoton;

        if (cfg->minenergy > 0.f) {
            obj["MinEnergy"] = cfg->minenergy;
        }

        {
            /* mcx_preprocess converts the boundary flags to indices of boundarycond/boundarydetflag */
            char bcstr[13] = {'\0'};
            int hasbc = 0;

            for (int i = 0; i < 12; i++) {
                char c = cfg->bc[i];
                const char* table = (i < 6) ? boundarycond : boundarydetflag;
                int nentry = (int)strlen(table);

                bcstr[i] = (c >= 0 && c < nentry) ? table[(int)c] : c;
                hasbc |= (c != 0 && bcstr[i] != table[0]);
            }

            if (hasbc) {
                obj["BCFlags"] = bcstr;
            }
        }

        if (cfg->outputformat >= 0) {
            obj["OutputFormat"] = outputformat[(int)cfg->outputformat];
        }

        if (cfg->outputtype >= 0) {
            char outputtypestr[2] = {outputtype[(int)cfg->outputtype], '\0'};
            obj["OutputType"] = outputtypestr;
        }

        root["Session"] = obj;
    }

    /* the "Forward" section */
    {
        jdata obj = jdata::object();
        obj["T0"] = cfg->tstart;
        obj["T1"] = cfg->tend;
        obj["Dt"] = cfg->tstep;
        root["Forward"] = obj;
    }

    /* the "Domain" section */
    {
        jdata obj = jdata::object();

        for (size_t i = 0; mediaformatid[i]; i++) {
            if ((unsigned int)cfg->mediabyte == mediaformatid[i]) {
                obj["MediaFormat"] = mediaformat[i];
                break;
            }
        }

        obj["LengthUnit"] = cfg->unitinmm;
        jdata media = jdata::array();

        for (unsigned int i = 0; i < cfg->medianum; i++) {
            jdata m = jdata::object();
            m["mua"] = cfg->prop[i].mua / cfg->unitinmm;
            m["mus"] = cfg->prop[i].mus / cfg->unitinmm;
            m["g"] = cfg->prop[i].g;
            m["n"] = cfg->prop[i].n;
            media.push_back(m);
        }

        obj["Media"] = media;

        if (cfg->polmedianum > 0 && cfg->polprop) {
            jdata mie = jdata::array();

            for (unsigned int i = 0; i < cfg->polmedianum; i++) {
                jdata m = jdata::object();
                m["mua"] = cfg->polprop[i].mua;
                m["radius"] = cfg->polprop[i].r;
                m["rho"] = cfg->polprop[i].rho;
                m["nsph"] = cfg->polprop[i].nsph;
                m["nmed"] = cfg->polprop[i].nmed;
                mie.push_back(m);
            }

            obj["MieScatter"] = mie;
        }

        if (cfg->nphase > 2 && cfg->invcdf) { /* the reader adds the -1 and 1 end points */
            obj["InverseCDF"] = mcx_floatlist(cfg->invcdf + 1, cfg->nphase - 2);
        }

        obj["Dim"] = mcx_intlist(&(cfg->dim.x), 3);
        obj["OriginType"] = 1;
        root["Domain"] = obj;
    }

    /* the "Optode" section */
    {
        jdata obj = jdata::object(), sub = jdata::object();

        if (cfg->srctype >= 0) {
            sub["Type"] = srctypeid[(int)cfg->srctype];
        }

        /* additional sources are written as Nsrc x 4 Pos/Dir/Param1/Param2 arrays, with the source
           weight in Pos(:,4); detectors that mcx_preprocess appended as adjoint sources are left
           out, as they are appended again when the file is loaded */
        int nextra = cfg->extrasrclen;

        if ((MCX_IS_ADJOINT_TYPE(cfg->outputtype) || cfg->srcid == -2) && cfg->seed != SEED_FROM_FILE && cfg->detnum > 0 && cfg->detdir != NULL) {
            nextra -= cfg->detnum;
        }

        if (nextra > 0 && cfg->srcdata) {
            const char* fieldname[4] = {"Pos", "Dir", "Param1", "Param2"};
            const float* first[4] = {&(cfg->srcpos.x), &(cfg->srcdir.x), &(cfg->srcparam1.x), &(cfg->srcparam2.x)};

            for (int j = 0; j < 4; j++) {
                jdata rows = jdata::array();
                rows.push_back((j == 1) ? mcx_dirtojson(first[j]) : mcx_floatlist(first[j], 4));

                for (int i = 0; i < nextra; i++) {
                    const float4* f[4] = {&cfg->srcdata[i].srcpos, &cfg->srcdata[i].srcdir, &cfg->srcdata[i].srcparam1, &cfg->srcdata[i].srcparam2};
                    rows.push_back((j == 1) ? mcx_dirtojson(&f[j]->x) : mcx_floatlist(&f[j]->x, 4));
                }

                sub[fieldname[j]] = rows;
            }
        } else {
            sub["Pos"] = mcx_floatlist(&(cfg->srcpos.x), 3);

            if (cfg->srcpos.w != 1.f) {
                sub["Weight"] = cfg->srcpos.w;
            }

            sub["Dir"] = mcx_dirtojson(&(cfg->srcdir.x));
            sub["Param1"] = mcx_floatlist(&(cfg->srcparam1.x), 4);
            sub["Param2"] = mcx_floatlist(&(cfg->srcparam2.x), 4);
        }

        sub["SrcNum"] = (int)cfg->srcnum;

        if (cfg->lambda > 0.f) {
            sub["WaveLength"] = cfg->lambda;
        }

        if (cfg->polmedianum > 0) {
            sub["IQUV"] = mcx_floatlist(&(cfg->srciquv.x), 4);
        }

        if (cfg->omega > 0.f) { /* the file stores the frequency in Hz, cfg->omega is 2*pi*f */
            sub["Frequency"] = cfg->omega / TWO_PI;
        }

        if (cfg->nangle > 0 && cfg->angleinvcdf) {
            sub["AngleInverseCDF"] = mcx_floatlist(cfg->angleinvcdf, cfg->nangle);
        }

        if (cfg->srcid) {
            sub["ID"] = cfg->srcid;
        }

        if (cfg->srcpattern) {
            /* the pattern is column-major (x fastest); the JData array is written row-major */
            uint dims[3] = {cfg->srcnum, (uint)cfg->srcparam1.w, (uint)cfg->srcparam2.w}, ndim = 2 + (cfg->srcnum > 1);
            uint* pdims = dims + (cfg->srcnum == 1);

            if (cfg->srctype == MCX_SRC_PATTERN3D) { /* a volumetric pattern of srcparam1.{x,y,z} voxels */
                dims[0] = (uint)cfg->srcparam1.x;
                dims[1] = (uint)cfg->srcparam1.y;
                dims[2] = (uint)cfg->srcparam1.z;
                ndim = 3;
                pdims = dims;
            }

            uint nx = pdims[0], ny = (ndim > 1) ? pdims[1] : 1, nz = (ndim > 2) ? pdims[2] : 1;
            fkeep.resize((size_t)nx * ny * nz);

            for (uint x = 0; x < nx; x++)
                for (uint y = 0; y < ny; y++)
                    for (uint z = 0; z < nz; z++) {
                        fkeep[((size_t)x * ny + y) * nz + z] = cfg->srcpattern[((size_t)z * ny + y) * nx + x];
                    }

            sub["Pattern"] = mcx_ndarray(fkeep.data(), jdai::DType::Single, std::vector<uint64_t>(pdims, pdims + ndim), false);
        }

        obj["Source"] = sub;
        jdata dets = jdata::array();

        for (unsigned int i = 0; i < cfg->detnum; i++) {
            jdata d = jdata::object();
            d["Pos"] = mcx_floatlist(&(cfg->detpos[i].x), 3);
            d["R"] = cfg->detpos[i].w;

            if (cfg->detdir) {
                d["Dir"] = mcx_floatlist(&(cfg->detdir[i].x), 4);
            }

            dets.push_back(d);
        }

        obj["Detector"] = dets;

        if (cfg->sdmap && cfg->sdmaplen) {
            jdata map = jdata::array();

            for (unsigned int i = 0; i < cfg->sdmaplen; i++) {
                int pair[2] = {(int)cfg->sdmap[i << 1] + 1, (int)cfg->sdmap[(i << 1) + 1] + 1};
                map.push_back(mcx_intlist(pair, 2));
            }

            obj["SDMap"] = map;
        }

        root["Optode"] = obj;
    }

    /* save the shape constructs when they define the whole domain (with a Grid object, such as the
       built-in benchmarks); a -P/--shapes overlay applied over the volume or shapes of the input file
       does not, and saving it alone loses the base domain, so the rasterized volume is saved instead */
    if (cfg->shapedata && (cfg->vol == NULL || strstr(cfg->shapedata, "\"Grid\"") != NULL)) {
        jdata* shape = mcx_jparse(cfg->shapedata, false);

        if (shape == NULL) {
            MCX_ERROR(-1, "the input shape construct is not a valid JSON object");
        }

        const jdata* sp = mcxj::find(shape, "Shapes");
        root["Shapes"] = sp ? *sp : *shape;
        delete shape;
    } else if (cfg->mediabyte == MEDIA_MUA_FLOAT || cfg->mediabyte == MEDIA_AS_F2H || cfg->mediabyte == MEDIA_ASGN_F2H || cfg->mediabyte == MEDIA_2LABEL_SPLIT) {
        /* continuous and split-voxel media: undo the conversions in mcx_loadvolume/mcx_preprocess
           and save the file representation (floats in 1/mm, or the 8-byte svmc records as
           uint64), row-major with the per-voxel components in the last dimension */
        uint dimxy = cfg->dim.x * cfg->dim.y, dimyz = cfg->dim.y * cfg->dim.z;
        uint ncomp = (cfg->mediabyte == MEDIA_MUA_FLOAT || cfg->mediabyte == MEDIA_2LABEL_SPLIT) ? 1 : ((cfg->mediabyte == MEDIA_AS_F2H) ? 2 : 4);
        uint datalen = dimxy * cfg->dim.z;
        int elembytes = (cfg->mediabyte == MEDIA_2LABEL_SPLIT) ? 8 : sizeof(float);
        bkeep.assign((size_t)datalen * ncomp * elembytes, 0);
        uint8_t* buf = bkeep.data();
        float* fbuf = (float*)buf;

        for (uint z = 0; z < cfg->dim.z; z++)
            for (uint y = 0; y < cfg->dim.y; y++)
                for (uint x = 0; x < cfg->dim.x; x++) {
                    size_t row = (size_t)x * dimyz + y * cfg->dim.z + z;
                    size_t col = cfg->isrowmajor ? row : (size_t)z * dimxy + y * cfg->dim.x + x;  /* before mcx_preprocess, a JData volume is still row-major */
                    unsigned int v = cfg->vol[col];

                    if (cfg->mediabyte == MEDIA_2LABEL_SPLIT && cfg->isdumpjson == 2) {
                        /* --dumpjson 2 dumps before mcx_preprocess, the records are still in file order */
                        memcpy(buf + row * 8, (uint8_t*)cfg->vol + col * 8, 8);
                    } else if (cfg->mediabyte == MEDIA_2LABEL_SPLIT) {
                        /* mcx_preprocess split each 8-byte svmc record into two 32-bit planes
                           with the byte order reversed; rebuild the record in file order */
                        union {
                            unsigned char c[8];
                            unsigned int  i[2];
                        } b2u;
                        b2u.i[1] = v;
                        b2u.i[0] = cfg->vol[col + datalen];

                        for (int k = 0; k < 8; k++) {
                            buf[row * 8 + k] = b2u.c[7 - k];
                        }
                    } else if (cfg->mediabyte == MEDIA_MUA_FLOAT) {
                        union {
                            unsigned int i;
                            float f;
                        } u;
                        u.i = v;
                        fbuf[row] = (v == 0) ? NAN : u.f / cfg->unitinmm;
                    } else {
                        float* f = fbuf + row * ncomp;
                        f[0] = (v == 0) ? NAN : mcx_half2float(v & 0xFFFF) / cfg->unitinmm;
                        f[1] = (v == 0) ? NAN : mcx_half2float(v >> 16) / cfg->unitinmm;

                        if (cfg->mediabyte == MEDIA_ASGN_F2H) {
                            unsigned int gn = cfg->vol[col + datalen];
                            f[2] = mcx_half2float(gn & 0xFFFF);
                            f[3] = mcx_half2float(gn >> 16);
                        }
                    }
                }

        std::vector<uint64_t> dims = {cfg->dim.x, cfg->dim.y, cfg->dim.z};

        if (ncomp > 1) {
            dims.push_back(ncomp);
        }

        root["Shapes"] = mcx_ndarray(buf, (cfg->mediabyte == MEDIA_2LABEL_SPLIT) ? jdai::DType::UInt64 : jdai::DType::Single, dims, false);
    } else { /* if shape info is not available, save volume to JData constructs */
        uint datalen = cfg->dim.x * cfg->dim.y * cfg->dim.z;
        int bytes = (cfg->mediabyte == 1) ? 1 : ((cfg->mediabyte == 2) ? 2 : 4);
        std::vector<uint64_t> dims = {cfg->dim.x, cfg->dim.y, cfg->dim.z};

        bkeep.assign((size_t)datalen * bytes, 0);

        for (uint z = 0; z < cfg->dim.z; z++)
            for (uint y = 0; y < cfg->dim.y; y++)
                for (uint x = 0; x < cfg->dim.x; x++) {
                    size_t row = ((size_t)x * cfg->dim.y + y) * cfg->dim.z + z;
                    /* before mcx_preprocess (--dumpjson 2), a JData volume is still row-major */
                    unsigned int v = cfg->vol[cfg->isrowmajor ? row : ((size_t)z * cfg->dim.y + y) * cfg->dim.x + x];

                    if (bytes == 1) {
                        bkeep[row] = v & 0xFF;
                    } else if (bytes == 2) {
                        ((uint16_t*)bkeep.data())[row] = v & 0xFFFF;
                    } else { /* packed 32-bit formats, such as labelplus, are saved as is */
                        ((uint32_t*)bkeep.data())[row] = (cfg->mediabyte <= 4) ? (v & MED_MASK) : v;
                    }
                }

        root["Shapes"] = mcx_ndarray(bkeep.data(), bytes == 1 ? jdai::DType::UInt8 : (bytes == 2 ? jdai::DType::UInt16 : jdai::DType::UInt32), dims, false);
    }

    /* now save JSON to file */
    char name[MAX_FULL_PATH];

    if (strcmp(filename, "-") && cfg->rootpath[0]) { /* save the dump in RootPath, as mcx does */
        snprintf(name, MAX_FULL_PATH, "%s%c%s", cfg->rootpath, pathsep, filename);
    } else {
        snprintf(name, MAX_FULL_PATH, "%s", filename);
    }

    neurojson::SaveOptions o = mcx_saveopt(cfg, false, false);
    jdai::Format f = jdai::format_of_path(name);

    if (f == jdai::Format::BJData) {
        o = mcx_saveopt(cfg, true, false);
    }

    if (o.jdata.compression.empty() && f != jdai::Format::BJData) {
        o.jdata.compression = "base64";
    }

    mcx_jsave(root, name, o, false, 0, cfg);
}

/*==============================================================================
  Volumes from JNIfTI and JData files
==============================================================================*/

/**
 * @brief Load the volume of a JNIfTI (.jnii, .bnii) or JData (.jdt, .jdb, .bjd) file: its NIFTIData,
 *        else its first top-level array; Domain.Dim and the media format come from the array
 *
 * @return 1 if the file name is one of these formats (the volume is then loaded), 0 otherwise
 */

int mcx_loadjdatavolume(char* filename, Config* cfg) {
    if (!mcx_isjdatafile(filename)) {
        return 0;
    }

    jdata root;
    jdai::LoadOptions opt;
    opt.decode = false;

    try {
        root = jdai::load(filename, opt);
    } catch (const std::exception& e) {
        char msg[MAX_FULL_PATH];
        snprintf(msg, MAX_FULL_PATH, "can not read the volume file %s: %s", filename, e.what());
        MCX_ERROR(-5, msg);
    }

    const jdata* vol = mcxj::find(&root, "NIFTIData");

    for (size_t i = 0; vol == NULL && root.is_object() && i < root.size(); i++) {
        const jdata& v = root.members()[i].second;

        if (v.is_ndarray() || mcxj::find(&v, "_ArraySize_")) {
            vol = &v;
        }
    }

    if (vol == NULL) {
        MCX_ERROR(-5, "the volume file has no NIFTIData or other array");
    }

    int ndim;
    uint dims[4] = {1, 1, 1, 1};
    std::string type;
    char* buf = NULL;

    mcx_jdecode(vol, (void**)&buf, &ndim, dims, 4, type, cfg, 1);
    memcpy(&(cfg->dim.x), dims, sizeof(uint) * 3);
    mcx_loadvolume(buf, cfg, 1);
    free(buf);
    return 1;
}

/*==============================================================================
  Replay seeds
==============================================================================*/

/**
 * @brief Load previously saved photon seeds from a .jdt (or legacy .jdat) or .jdb file for replay
 *
 * @param[in] filename: the name/path of the file produced from the baseline simulation
 * @param[in,out] cfg: simulation configuration
 */

void mcx_loadseedjdat(char* filename, Config* cfg) {
    jdata root;
    jdai::LoadOptions opt;
    opt.decode = false;

    {
        std::string buf;

        if (!mcx_readfile(filename, buf)) {
            MCX_ERROR(-6, "fail to open the specified seed jdata file");
        }

        try {
            root = jdai::load_bytes((const uint8_t*)buf.data(), buf.size(), opt);
        } catch (const std::exception&) {
            MCX_ERROR(-1, "invalid jdat file");
        }
    }

    const jdata* obj = mcxj::find(&root, "MCXData");
    const jdata* photondata = mcxj::find(obj, "PhotonData");
    const jdata* info = mcxj::find(obj, "Info");
    const jdata* ppathdata = mcxj::find(photondata, "ppath");
    const jdata* seed = mcxj::find(photondata, "seed");
    const jdata* detid = mcxj::find(photondata, "detid");

    if (!seed || !ppathdata || !detid || !info) {
        MCX_ERROR(-1, "invalid jdat file, expect MCXData.PhotonData.seed, .detid and .ppath");
    }

    int ndim;
    uint dims[3] = {1, 1, 1};
    float* ppath = NULL;
    std::string type;
    History his;

    memset(&his, 0, sizeof(History));

    /* the number of photons and the bytes of each seed: _ArraySize_, or the dims of a typed array */
    mcx_jdecode(seed, (void**)&cfg->replay.seed, &ndim, dims, 2, type, cfg, 0);
    his.savedphoton = dims[0];
    his.seedbyte = (ndim > 1) ? dims[1] : 1;
    his.unitinmm = mcxj::find(info, "LengthUnit") ? mcxj::num(mcxj::find(info, "LengthUnit")) : 1.f;

    cfg->nphoton = his.savedphoton;
    cfg->seed = SEED_FROM_FILE;

    dims[1] = 1;
    mcx_jdecode(ppathdata, (void**)&ppath, &ndim, dims, 2, type, cfg, 0);
    his.maxmedia = (ndim > 1) ? dims[1] : 1;

    mcx_jdecode(detid, (void**)&cfg->replay.detid, &ndim, dims, 2, type, cfg, 0);

    cfg->replay.weight = (float*)malloc(his.savedphoton * sizeof(float));
    cfg->replay.tof = (float*)calloc(his.savedphoton, sizeof(float));
    mcx_replayprep(cfg->replay.detid, ppath, &his, cfg);

    if (ppath) {
        free(ppath);
    }
}

/*==============================================================================
  JData arrays from C (used by the unit tests)
==============================================================================*/

/**
 * @brief An array as a JData-annotated object, the way the output files store it
 *
 * @return malloc'ed JSON text (isbjd 0) or BJData bytes (isbjd 1) of {"a": array}, *len bytes; NULL on error
 */

char* mcx_jdata_encode(void* vol, int ndim, uint* dims, const char* type, int zipid, int iscol, int isbjd, size_t* len, Config* cfg) {
    jdata root = jdata::object();
    int oldzip = cfg->zipid;

    cfg->zipid = zipid;
    neurojson::SaveOptions o = mcx_saveopt(cfg, isbjd != 0, false);
    cfg->zipid = oldzip;
    o.json.indent = "";
    o.json.final_newline = false;

    try {
        root["a"] = mcx_ndarray(vol, mcx_dtype(type), std::vector<uint64_t>(dims, dims + ndim), iscol != 0);
        std::string bytes = jdai::save_bytes(root, o);
        char* out = (char*)malloc(bytes.size() + 1);
        memcpy(out, bytes.data(), bytes.size());
        out[bytes.size()] = '\0';

        if (len) {
            *len = bytes.size();
        }

        return out;
    } catch (const std::exception&) {
        return NULL;
    }
}

/**
 * @brief Decode a JData array given as JSON text or BJData bytes: the object itself or {"a": object}
 *
 * @param[out] type: its JData type name (at least 16 bytes)
 * @return 0; malformed arrays are errors (MCX_ERROR)
 */

int mcx_jdata_decode(const char* data, size_t len, void** vol, int* ndim, uint* dims, int maxdim, char* type, Config* cfg) {
    jdai::LoadOptions opt;
    jdata root;
    std::string t;

    opt.decode = false;

    try {
        root = jdai::load_bytes((const uint8_t*)data, len ? len : strlen(data), opt);
    } catch (const std::exception&) {
        MCX_ERROR(-1, "invalid JData array");
    }

    const jdata* node = (root.is_object() && root.size() == 1 && root.contains("a")) ? &root["a"] : &root;
    int ret = mcx_jdecode(node, vol, ndim, dims, maxdim, t, cfg, 1);

    if (type) {
        snprintf(type, 16, "%s", t.c_str());
    }

    return ret;
}

#endif /* MCX_CONTAINER */
