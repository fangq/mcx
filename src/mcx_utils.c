/***************************************************************************//**
**  \mainpage Monte Carlo eXtreme - GPU accelerated Monte Carlo Photon Migration
**
**  \author Qianqian Fang <q.fang at neu.edu>
**  \copyright Qianqian Fang, 2009-2026
**
**  \section sref Reference
**  \li \c (\b Fang2009) Qianqian Fang and David A. Boas,
**          <a href="http://www.opticsinfobase.org/abstract.cfm?uri=oe-17-22-20178">
**          "Monte Carlo Simulation of Photon Migration in 3D Turbid Media Accelerated
**          by Graphics Processing Units,"</a> Optics Express, 17(22) 20178-20190 (2009).
**  \li \c (\b Yu2018) Leiming Yu, Fanny Nina-Paravecino, David Kaeli, and Qianqian Fang,
**          "Scalable and massively parallel Monte Carlo photon transport
**           simulations for heterogeneous computing platforms," J. Biomed. Optics,
**           23(1), 010504, 2018. https://doi.org/10.1117/1.JBO.23.1.010504
**  \li \c (\b Yan2020) Shijie Yan and Qianqian Fang* (2020), "Hybrid mesh and voxel
**          based Monte Carlo algorithm for accurate and efficient photon transport
**          modeling in complex bio-tissues," Biomed. Opt. Express, 11(11)
**          pp. 6262-6270. https://doi.org/10.1364/BOE.409468
**
**  \section sformat Formatting
**          Please always run "make pretty" inside the \c src folder before each commit.
**          The above command requires \c astyle to perform automatic formatting.
**
**  \section slicense License
**          GPL v3, see LICENSE.txt for details
*******************************************************************************/

/***************************************************************************//**
\file    mcx_utils.c

@brief   Simulation configuration and command line option handling
*******************************************************************************/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <ctype.h>
#include <errno.h>
#include <time.h>

#ifndef WIN32
    #include <sys/ioctl.h>
#endif
#include <sys/types.h>
#include <sys/stat.h>
#ifdef WIN32
    #include <direct.h>
    #define mkdir(path, mode) _mkdir(path)
#endif
#include "mcx_utils.h"
#include "mcx_const.h"
#include "mcx_shapes.h"
#include "mcx_core.h"
#include "mcx_bench.h"
#include "mcx_mie.h"
#include "mcx_neurojson.h"
#include "mcx_lang.h"

#if defined(_WIN32) && defined(USE_OS_TIMER) && !defined(MCX_CONTAINER)
    #include "mmc_tictoc.h"
#endif

#ifdef WIN32
    char pathsep = '\\';
#else
    char pathsep = '/';
#endif

/**
 * Macro to include unit name and line number in the error message
 */
#define MCX_ASSERT(a)  (!(a) && (mcx_error(-1,"input error",__FILE__,__LINE__),1) ); /* exit with a non-zero code */

#define MIN_HEADER_SIZE 348    /**< Analyze header size */
#define NII_HEADER_SIZE 352    /**< NIFTI header size */
#define GL_RGBA32F 0x8814

/**
 * Short command line options
 * If a short command line option is '-' that means it only has long/verbose option.
 * Array terminates with '\0'.
 * Currently un-used options: cCJoy0-9
 */

const char shortopt[] = {'h', 'i', 'f', 'n', 't', 'T', 's', 'a', 'g', 'b', '-', 'z', 'u', 'H', 'P',
                         'd', 'r', 'S', 'p', 'e', 'U', 'R', 'l', 'L', '-', 'I', '-', 'G', 'M', 'A', 'E', 'v', 'D',
                         'k', 'q', 'Y', 'O', 'F', '-', '-', 'x', 'X', '-', 'K', 'm', 'V', 'B', 'W', 'w', '-',
                         'Q', '-', 'Z', 'j', '-', '-', '-', 'N', 'y', '-', '\0'
                        };

/**
 * Long command line options
 * The length of this array must match the length of shortopt[], terminates with ""
 */
const char* fullopt[] = {"--help", "--interactive", "--input", "--photon",
                         "--thread", "--blocksize", "--session", "--array",
                         "--gategroup", "--reflect", "--reflectin", "--srcfrom0",
                         "--unitinmm", "--maxdetphoton", "--shapes", "--savedet",
                         "--repeat", "--save2pt", "--printlen", "--minenergy",
                         "--normalize", "--skipradius", "--log", "--listgpu", "--faststep",
                         "--printgpu", "--root", "--gpu", "--dumpmask", "--autopilot",
                         "--seed", "--version", "--debug", "--voidtime", "--saveseed",
                         "--replaydet", "--outputtype", "--outputformat", "--maxjumpdebug",
                         "--maxvoidstep", "--saveexit", "--saveref", "--gscatter", "--mediabyte",
                         "--momentum", "--specular", "--bc", "--workload", "--savedetflag",
                         "--internalsrc", "--bench", "--dumpjson", "--zip", "--json", "--atomic",
                         "--srcid", "--trajstokes", "--net", "--lang", "--jdata", ""
                        };

/**
 * Output data types
 * x: fluence rate
 * f: fluence
 * e: energy deposition
 * j: jacobian for mua
 * p: scattering counts for computing Jacobians for mus
 * m: momentum transfer in replay
 * r: frequency domain/RF mua Jacobian by replay
 * l: total path lengths in each voxel
 * s : frequency domain/RF mus Jacobian by replay
 * t : weighted average of time-of-flight x total path length in each voxel
 * b : weighted average of time-of-flight x total scattering count in each voxel
 */

const char outputtype[] = {'x', 'f', 'e', 'j', 'p', 'm', 'r', 'l', 's', 't', 'b', 'a', 'd', 'u', 'v', 'w', 'q', '\0'};
/*                          flux flnc enrg jcbn wp  dcs  rf  plen rfms wltof wptof adj  D   mus  musp muad mamp */

/**
 * Debug flags
 * R: debug random number generator
 * M: record photon movement and trajectory
 * P: show progress bar
 */

const char debugflag[] = {'R', 'M', 'P', 'T', '\0'};

/**
 * Recorded fields for detected photons
 * D: detector ID (starting from 1) [1]
 * S: partial scattering event count [#media]
 * P: partial path lengths [#media]
 * M: momentum transfer [#media]
 * X: exit position [3]
 * V: exit direction vector [3]
 * W: initial weight [1]
 */

const char saveflag[] = {'D', 'S', 'P', 'M', 'X', 'V', 'W', 'I', '\0'};

/**
 * Output file format
 * mc2: binary mc2 format to store fluence volume data
 * nii: output fluence in nii format
 * hdr: output volume in Analyze hdr/img format
 * ubj: output volume in unversal binary json format (not implemented)
 * tx3: a simple 3D texture format
 * jnii: NeuroJSON JNIfTI format (JSON compatible)
 * bnii: NeuroJSON binary JNIfTI format (binary JSON format BJData compatible)
 */

const char* outputformat[] = {"mc2", "nii", "hdr", "ubj", "tx3", "jnii", "bnii", ""};

/**
 * Boundary condition (BC) types
 * _: no condition (fallback to isreflect)
 * r: Fresnel boundary
 * a: total absorption BC
 * m: total reflection (mirror) BC
 * c: cyclic BC
 */

const char boundarycond[] = {'_', 'r', 'a', 'm', 'c', '\0'};

/**
 * Boundary detection flags
 * 0: do not detect photon
 * 1: detect photon at that boundary
 */

const char boundarydetflag[] = {'0', '1', '\0'};

/**
 * Source type specifier
 * User can specify the source type using a string
 */

const char* srctypeid[] = {"pencil", "isotropic", "cone", "gaussian", "planar",
                           "pattern", "fourier", "arcsine", "disk", "fourierx", "fourierx2d", "zgaussian",
                           "line", "slit", "pencilarray", "pattern3d", "hyperboloid", "ring", ""
                          };


/**
 * Media byte format
 * User can specify the source type using a string
 */

const unsigned int mediaformatid[] = {1, 2, 4, 96, 97, 98, 99, 100, 101, 102, 103, 104, 0};
const char* mediaformat[] = {"byte", "short", "integer", "asgn_float", "svmc", "mixlabel", "labelplus",
                             "muamus_float", "mua_float", "muamus_half", "asgn_byte", "muamus_short", ""
                            };

/**
 * Flag to decide if parameter has been initialized over command line
 */

char flagset[256] = {'\0'};

const char* zipformat[] = {"zlib", "gzip", "base64", "lzip", "lzma", "lz4", "lz4hc", ""};


/**
 * JSON object to store translations for suppored languages
 */


/**
 * @brief Initializing the simulation configuration with default values
 *
 * Constructor of the simulation configuration, initializing all field to default values
 */

void mcx_initcfg(Config* cfg) {
    cfg->medianum = 0;
    cfg->polmedianum = 0;
    cfg->mediabyte = 1;      /** expect 1-byte per medium index, use --mediabyte to set to 2 or 4 */
    cfg->detnum = 0;
    cfg->dim.x = 0;
    cfg->dim.y = 0;
    cfg->dim.z = 0;
    cfg->steps.x = 1.f;
    cfg->steps.y = 1.f;
    cfg->steps.z = 1.f;
    cfg->nblocksize = 64;    /** in theory, mcx can use min block size 32 because no communication between threads, but 64 seems to work the best */
    cfg->nphoton = 0;
    cfg->nthread = (1 << 14); /** launch many threads to saturate the device to maximize throughput */
    cfg->isrowmajor = 0;     /** default is Matlab array */
    cfg->maxgate = 0;
    cfg->isreflect = 1;
    cfg->isref3 = 1;
    cfg->isrefint = 0;
    cfg->isnormalized = 1;
    cfg->issavedet = 1;      /** output detected photon data by default, use -d 0 to disable */
    cfg->respin = 1;
    cfg->issave2pt = 1;
    cfg->isgpuinfo = 0;
    cfg->prop = NULL;
    cfg->polprop = NULL;
    cfg->detpos = NULL;
    cfg->detdir = NULL;
    cfg->sdmap = NULL;
    cfg->sdmaplen = 0;
    cfg->smatrix = NULL;
    cfg->vol = NULL;
    cfg->session[0] = '\0';
    cfg->printnum = 0;
    cfg->minenergy = 0.f;
    cfg->flog = stdout;
    cfg->sradius = -2.f;
    cfg->rootpath[0] = '\0';
    cfg->gpuid = 0;
    cfg->issrcfrom0 = 0;
    cfg->tstart = 0.f;
    cfg->tend = 0.f;
    cfg->tstep = VERY_BIG;
    cfg->unitinmm = 1.f;
    cfg->isdumpmask = 0;
    cfg->isdumpjson = 0;
    cfg->srctype = 0;;       /** use pencil beam as default source type */
    cfg->maxdetphoton = 1000000;
    cfg->maxjumpdebug = 10000000;
    cfg->exportdebugdata = NULL;
    cfg->debugdatalen = 0;
    cfg->autopilot = 1;
    cfg->seed = 0x623F9A9E;  /** default RNG seed, a big integer, with a hidden meaning :) */
    cfg->exportfield = NULL;
    cfg->exportjacob = NULL;
    cfg->exportdetected = NULL;
    cfg->energytot = 0.f;
    cfg->energyabs = 0.f;
    cfg->energyesc = 0.f;
#ifndef MCX_CONTAINER
    cfg->zipid = zmZlib;
    cfg->ziplevel = 0;
    cfg->zipthread = 0;
    cfg->zipshuffle = 0;
    cfg->zipmin = 0;
    cfg->bjalign = 0;
    cfg->zipchunkndim = 0;
    cfg->zipindex = 0;
    cfg->zipconst = 0;
#endif
    cfg->omega = 0.f;
    cfg->lambda = 0.f;
    memset(&(cfg->srciquv), 0, sizeof(float4)); /** unpolarized source, as mcx-cl; it was left uninitialized */
    cfg->srciquv.x = 1.f;
    /*cfg->his=(History){{'M','C','X','H'},1,0,0,0,0,0,0,1.f,{0,0,0,0,0,0,0}};*/   /** This format is only supported by C99 */
    memset(&cfg->his, 0, sizeof(History));
    memcpy(cfg->his.magic, "MCXH", 4);
    cfg->his.version = 1;
    cfg->his.unitinmm = 1.f;
    cfg->his.normalizer = 1.f;
    cfg->normalizer = 1.f;   /** stat.normalizer of a run without normalization; it was left uninitialized */
    cfg->his.respin = 1;
    cfg->his.srcnum = 1;
    cfg->savedetflag = 0x5;
    cfg->his.savedetflag = cfg->savedetflag;
    cfg->shapedata = NULL;
    cfg->extrajson = NULL;
    cfg->seeddata = NULL;
    cfg->maxvoidstep = 1000;
    cfg->voidtime = 1;
    cfg->srcpattern = NULL;
    cfg->srcnum = 1;
    cfg->debuglevel = 0;
    cfg->issaveseed = 0;
    cfg->issaveexit = 0;
    cfg->istrajstokes = 0;
    cfg->ismomentum = 0;
    cfg->internalsrc = 0;
    cfg->replay.seed = NULL;
    cfg->replay.weight = NULL;
    cfg->replay.tof = NULL;
    cfg->replay.detid = NULL;
    cfg->replaydet = 0;
    cfg->seedfile[0] = '\0';
    cfg->outputtype = otFlux;
    cfg->outputformat = ofJNifti;
    cfg->detectedcount = 0;
    cfg->runtime = 0;
    cfg->faststep = 0;
    cfg->srcpos.w = 1.f;
    cfg->srcdir.w = 0.f;
    cfg->issaveref = 0;
    cfg->isspecular = 0;
    cfg->dx = cfg->dy = cfg->dz = NULL;
    cfg->gscatter = 1e9;   /** by default, honor anisotropy for all scattering, use --gscatter to reduce it */
    cfg->nphase = 0;
    cfg->invcdf = NULL;
    cfg->nangle = 0;
    cfg->angleinvcdf = NULL;
    cfg->srcid = 0;
    cfg->extrasrclen = 0;
    cfg->his.totalsource = cfg->extrasrclen + 1;
    cfg->srcdata = NULL;
    memset(cfg->jsonfile, 0, MAX_PATH_LENGTH);
    memset(cfg->langid, 0, MAX_LANG_ID);
    memset(cfg->bc, 0, 13);
    memset(&(cfg->srcparam1), 0, sizeof(float4));
    memset(&(cfg->srcparam2), 0, sizeof(float4));
    memset(cfg->deviceid, 0, MAX_DEVICE);
    memset(cfg->workload, 0, MAX_DEVICE * sizeof(float));
    cfg->deviceid[0] = '1'; /** use the first GPU device by default*/
#if defined(MCX_CONTAINER)
#ifndef PYBIND11_VERSION_MAJOR
    cfg->parentid = mpMATLAB;
#else
    cfg->parentid = mpPython;
#endif
#else
    cfg->parentid = mpStandalone;
#endif

    if (!mcx_lang) {
        char* envlocale = getenv( "MCX_LANG" );

        if (envlocale) {
            int idx;
            char langid[6] = {'\0'};
            strncpy(langid, envlocale, 5);
            idx = mcx_keylookup(langid, languagename);

            if (idx == -1) {
                MCX_FPRINTF(cfg->flog, "Unsupported language ID (%s), fallback to default\n", langid);
            } else {
                mcx_setlang(translations[idx]);
            }
        }
    }
}

/**
 * @brief Reset and clear the GPU information data structure
 *
 * Clearing the GPU information data structure
 */

void mcx_cleargpuinfo(GPUInfo** gpuinfo) {
    if (*gpuinfo) {
        free(*gpuinfo);
        *gpuinfo = NULL;
    }
}

/**
 * @brief Clearing the simulation configuration data structure
 *
 * Destructor of the simulation configuration, delete all dynamically allocated members
 */

void mcx_clearcfg(Config* cfg) {
    if (cfg->medianum) {
        free(cfg->prop);
    }

    if (cfg->polmedianum) {
        free(cfg->polprop);
    }

    if (cfg->smatrix) {
        free(cfg->smatrix);
    }

    if (cfg->detnum) {
        free(cfg->detpos);

        if (cfg->detdir) {
            free(cfg->detdir);
        }
    }

    if (cfg->sdmap) {
        free(cfg->sdmap);
        cfg->sdmap = NULL;
        cfg->sdmaplen = 0;
    }

    if (cfg->dim.x && cfg->dim.y && cfg->dim.z) {
        free(cfg->vol);
    }

    if (cfg->srcpattern) {
        free(cfg->srcpattern);
    }

    if (cfg->replay.weight) {
        free(cfg->replay.weight);
    }

    if (cfg->replay.seed) {
        free(cfg->replay.seed);
    }

    if (cfg->replay.tof) {
        free(cfg->replay.tof);
    }

    if (cfg->replay.detid) {
        free(cfg->replay.detid);
    }

    if (cfg->dx) {
        free(cfg->dx);
    }

    if (cfg->dy) {
        free(cfg->dy);
    }

    if (cfg->dz) {
        free(cfg->dz);
    }

    if (cfg->exportfield) {
        free(cfg->exportfield);
    }

    if (cfg->exportjacob) {
        free(cfg->exportjacob);
        cfg->exportjacob = NULL;
    }

    if (cfg->exportdetected) {
        free(cfg->exportdetected);
    }

    if (cfg->exportdebugdata) {
        free(cfg->exportdebugdata);
    }

    if (cfg->seeddata) {
        free(cfg->seeddata);
    }

    if (cfg->shapedata) {
        free(cfg->shapedata);
    }

    if (cfg->extrajson) {
        free(cfg->extrajson);
    }

    if (cfg->invcdf) {
        free(cfg->invcdf);
    }

    if (cfg->angleinvcdf) {
        free(cfg->angleinvcdf);
    }

    if (cfg->srcdata) {
        free(cfg->srcdata);
    }

    mcx_setlang(NULL);

    mcx_initcfg(cfg);
}

#ifndef MCX_CONTAINER

/**
 * @brief Save volumetric output (fluence etc) to an Nifty format binary file
 *
 * @param[in] dat: volumetric data to be saved
 * @param[in] len: total byte length of the data to be saved
 * @param[in] name: output file name (will append '.nii')
 * @param[in] type32bit: type of the data, only support 32bit per record
 * @param[in] outputformatid: decide if save as nii or analyze format
 * @param[in] cfg: simulation configuration
 */

void mcx_savenii(float* dat, size_t len, char* name, int type32bit, int outputformatid, Config* cfg) {
    FILE* fp;
    char fname[MAX_FULL_PATH] = {'\0'};
    nifti_1_header hdr;
    nifti1_extender pad = {{0, 0, 0, 0}};
    float* logval = dat;
    size_t i;

    memset((void*)&hdr, 0, sizeof(hdr));
    hdr.sizeof_hdr = MIN_HEADER_SIZE;
    hdr.dim[0] = 4;
    hdr.dim[1] = cfg->dim.x;
    hdr.dim[2] = cfg->dim.y;
    hdr.dim[3] = cfg->dim.z;
    hdr.dim[4] = len / (cfg->dim.x * cfg->dim.y * cfg->dim.z);
    hdr.datatype = type32bit;
    hdr.bitpix = 32;
    hdr.pixdim[1] = cfg->unitinmm;
    hdr.pixdim[2] = cfg->unitinmm;
    hdr.pixdim[3] = cfg->unitinmm;
    hdr.intent_code = NIFTI_INTENT_NONE;

    if (type32bit == NIFTI_TYPE_FLOAT32) {
        hdr.pixdim[4] = cfg->tstep * 1e6f;
    } else {
        /* write the label/detector mask pairs to a new buffer, dat may be cfg->vol in use */
        short* mask = (short*)malloc(len * 2 * sizeof(short));

        if (mask == NULL) {
            MCX_ERROR(-9, "can not allocate memory");
        }

        logval = (float*)mask;

        for (i = 0; i < len; i++) {
            mask[(i << 1)]    = (((unsigned int*)dat)[i] & MED_MASK);
            mask[(i << 1) + 1] = (((unsigned int*)dat)[i] & DET_MASK) >> 31;
        }

        hdr.datatype = NIFTI_TYPE_UINT16;
        hdr.bitpix = 16;
        hdr.dim[1] = 2;
        hdr.dim[2] = cfg->dim.x;
        hdr.dim[3] = cfg->dim.y;
        hdr.dim[4] = cfg->dim.z;
        hdr.pixdim[4] = cfg->unitinmm;
        hdr.pixdim[1] = 1.f;
    }

    if (outputformatid == ofNifti) {
        strncpy(hdr.magic, "n+1\0", 4);
        hdr.vox_offset = (float) NII_HEADER_SIZE;
    } else {
        strncpy(hdr.magic, "ni1\0", 4);
        hdr.vox_offset = (float)0;
    }

    hdr.scl_slope = 0.f;
    hdr.xyzt_units = NIFTI_UNITS_MM | NIFTI_UNITS_USEC;

    sprintf(fname, "%s.%s", name, outputformat[outputformatid]);

    if (( fp = fopen(fname, "wb")) == NULL) {
        MCX_ERROR(-9, "Error opening header file for write");
    }

    if (fwrite(&hdr, MIN_HEADER_SIZE, 1, fp) != 1) {
        MCX_ERROR(-9, "Error writing header file");
    }

    if (outputformatid == ofNifti) {
        if (fwrite(&pad, 4, 1, fp) != 1) {
            MCX_ERROR(-9, "Error writing header file extension pad");
        }

        if (fwrite(logval, (size_t)(hdr.bitpix >> 3), hdr.dim[1]*hdr.dim[2]*hdr.dim[3]*hdr.dim[4], fp) !=
                hdr.dim[1]*hdr.dim[2]*hdr.dim[3]*hdr.dim[4]) {
            MCX_ERROR(-9, "Error writing data to file");
        }

        fclose(fp);
    } else if (outputformatid == ofAnalyze) {
        fclose(fp);  /* close .hdr file */

        sprintf(fname, "%s.img", name);

        fp = fopen(fname, "wb");

        if (fp == NULL) {
            MCX_ERROR(-9, "Error opening img file for write");
        }

        if (fwrite(logval, (size_t)(hdr.bitpix >> 3), hdr.dim[1]*hdr.dim[2]*hdr.dim[3]*hdr.dim[4], fp) !=
                hdr.dim[1]*hdr.dim[2]*hdr.dim[3]*hdr.dim[4]) {
            MCX_ERROR(-9, "Error writing img file");
        }

        fclose(fp);
    } else {
        MCX_ERROR(-9, "Output format is not supported");
    }

    if (logval != dat) {
        free(logval);
    }
}






/**
 * @brief Save volumetric output (fluence etc) to mc2 format binary file
 *
 * @param[in] dat: volumetric data to be saved
 * @param[in] len: total byte length of the data to be saved
 * @param[in] cfg: simulation configuration
 */

void mcx_savedata(float* dat, size_t len, Config* cfg) {
    FILE* fp;
    char name[MAX_FULL_PATH];
    char fname[MAX_FULL_PATH + 10];
    unsigned int glformat = GL_RGBA32F;

    if (cfg->rootpath[0]) {
        sprintf(name, "%s%c%s", cfg->rootpath, pathsep, cfg->session);
    } else {
        sprintf(name, "%s", cfg->session);
    }

    if (cfg->outputformat == ofNifti || cfg->outputformat == ofAnalyze) {
        mcx_savenii(dat, len * (1 + (cfg->outputtype == otRF || cfg->outputtype == otRFmus)), name, NIFTI_TYPE_FLOAT32, cfg->outputformat, cfg);
        return;
    } else if (cfg->outputformat == ofJNifti || cfg->outputformat == ofBJNifti) {
        uint dims[6] = {cfg->dim.x, cfg->dim.y, cfg->dim.z, cfg->maxgate, cfg->srcnum, 1};
        float voxelsize[6] = {cfg->steps.x, cfg->steps.y, cfg->steps.z, cfg->tstep, 1, 1};

        if (cfg->extrasrclen && cfg->srcid < 0) {
            dims[5] = mcx_fieldslots(cfg);
        }

        if (cfg->seed == SEED_FROM_FILE && (cfg->replaydet == -1 && cfg->detnum > 1)) {
            dims[5] *= cfg->detnum;
        }

        if ((cfg->seed == SEED_FROM_FILE && (cfg->outputtype == otRF || cfg->outputtype == otRFmus)) ||
                (cfg->outputtype == otRF && cfg->seed != SEED_FROM_FILE && cfg->omega > 0.f)) {
            dims[5] *= 2;
        }

        if (MCX_IS_ADJOINT_TYPE(cfg->outputtype) && cfg->seed != SEED_FROM_FILE && cfg->detdir != NULL) {
            dims[0] = cfg->dim.x;
            dims[1] = cfg->dim.y;
            dims[2] = cfg->dim.z;
            dims[3] = mcx_jacchannels(cfg);  /* Ns*Nd, or the rows of cfg.sdmap */
            dims[4] = MCX_IS_DUAL_ADJOINT_TYPE(cfg->outputtype) ? 2 : 1;
            dims[5] = (cfg->omega > 0.f) ? 2 : 1;  /* RF: the real and imaginary parts */
        }

        if (cfg->outputformat == ofJNifti) {
            mcx_savejnii(dat, 5 + (dims[5] > 1), dims, voxelsize, name, 1, 1, cfg);
        } else {
            mcx_savebnii(dat, 5 + (dims[5] > 1), dims, voxelsize, name, 1, 1, cfg);
        }

        return;
    }

    sprintf(fname, "%s.%s", name, outputformat[(int)cfg->outputformat]);
    fp = fopen(fname, "wb");

    if (fp == NULL) {
        MCX_ERROR(-2, "can not save data to disk");
    }

    if (cfg->outputformat == ofTX3) {
        fwrite(&glformat, sizeof(unsigned int), 1, fp);
        fwrite(&(cfg->dim.x), sizeof(int), 3, fp);
    }

    fwrite(dat, sizeof(float), len * (1 + (cfg->outputtype == otRF || cfg->outputtype == otRFmus)), fp);
    fclose(fp);
}

/**
 * @brief Save detected photon data to mch format binary file
 *
 * @param[in] ppath: buffer pointing to the detected photon data (partial path etc)
 * @param[in] seeds: buffer pointing to the detected photon seed data
 * @param[in] count: number of detected photons
 * @param[in] doappend: flag if the new data is appended or write from the begining
 * @param[in] cfg: simulation configuration
 */

void mcx_savedetphoton(float* ppath, void* seeds, int count, int doappend, Config* cfg) {
    FILE* fp;
    char fhistory[MAX_FULL_PATH], filetag;

    if (cfg->outputformat == ofJNifti) {
        mcx_savejdet(ppath, seeds, count, doappend, cfg);
        return;
    }

    if (cfg->outputformat == ofBJNifti) {
        mcx_savejdb(ppath, seeds, count, doappend, cfg);
        return;
    }

    filetag = ((cfg->his.detected == 0  && cfg->his.savedphoton) ? 't' : 'h');

    if (cfg->rootpath[0]) {
        sprintf(fhistory, "%s%c%s.mc%c", cfg->rootpath, pathsep, cfg->session, filetag);
    } else {
        sprintf(fhistory, "%s.mc%c", cfg->session, filetag);
    }

    if (doappend) {
        fp = fopen(fhistory, "ab");
    } else {
        fp = fopen(fhistory, "wb");
    }

    if (fp == NULL) {
        MCX_ERROR(-2, "can not save data to disk");
    }

    fwrite(&(cfg->his), sizeof(History), 1, fp);
    fwrite(ppath, sizeof(float), count * cfg->his.colcount, fp);

    if (cfg->issaveseed && seeds != NULL) {
        fwrite(seeds, cfg->his.seedbyte, count, fp);
    }

    fclose(fp);
}



#endif

/**
 * @brief Print a message to the console or a log file
 *
 * @param[in] cfg: simulation configuration
 * @param[in] str: a string to be printed
 */

void mcx_printlog(Config* cfg, char* str) {
    if (cfg->flog) { /*stdout is 1*/
        MCX_FPRINTF(cfg->flog, "%s\n", str);
    }
}

/**
 * @brief Normalize the solution by multiplying a scaling factor
 *
 * @param[in,out] field: volumetric data before normalization
 * @param[in] scale: the scaling factor (or normalization factor) to be applied
 * @param[in] fieldlen: the length (floating point) of elements in the volume
 * @param[in] pidx: the index of the pattern to normalize when photon sharing is used
 * @param[in] srcnum: the stride between consecutive voxels when photon sharing is used
 */

void mcx_normalize(float field[], float scale, size_t fieldlen, int pidx, int srcnum) {
    int i;

    for (i = 0; i < fieldlen; i++) {
        field[i * srcnum + pidx] *= scale;
    }
}

/**
 * @brief Kahan summation: Add a sequence of finite precision floating point numbers
 *
 * Source: https://en.wikipedia.org/wiki/Kahan_summation_algorithm
 * @param[in,out] sum: sum of the squence before and after adding the next element
 * @param[in,out] kahanc: a running compensation for lost low-order bits
 * @param[in] input: the next element of the sequence
 */

void mcx_kahanSum(float* sum, float* kahanc, float input) {
    float kahany = input - *kahanc;
    float kahant = *sum + kahany;
    *kahanc = kahant - *sum - kahany;
    *sum = kahant;
}

/**
* @brief Retrieve mua for different cfg.vol formats to convert fluence back to energy in post-processing
*
* @param[out] output: medium absorption coefficient for the current voxel
* @param[in] mediaid: medium index of the current voxel
* @param[in] cfg: simulation configuration
*/

float mcx_updatemua(unsigned int mediaid, Config* cfg) {
    float mua = 0.f;

    if (cfg->mediabyte <= 4) {
        mua = cfg->prop[mediaid & MED_MASK].mua;
    } else if (cfg->mediabyte == MEDIA_MUA_FLOAT) {
        mua = fabs(*((float*)&mediaid));
    } else if (cfg->mediabyte == MEDIA_ASGN_BYTE) {
        union {
            unsigned i;
            unsigned char h[4];
        } val;
        val.i = mediaid & MED_MASK;
        mua = val.h[0] * (1.f / 255.f) * (cfg->prop[2].mua - cfg->prop[1].mua) + cfg->prop[1].mua;
    } else if (cfg->mediabyte == MEDIA_AS_SHORT) {
        union {
            unsigned int i;
            unsigned short h[2];
        } val;
        val.i = mediaid & MED_MASK;
        mua = val.h[0] * (1.f / 65535.f) * (cfg->prop[2].mua - cfg->prop[1].mua) + cfg->prop[1].mua;
    }

    return mua;
}

/**
 * @brief Force flush the command line to print the message
 *
 * @param[in] cfg: simulation configuration
 */

void mcx_flush(Config* cfg) {
#if defined(MCX_CONTAINER) && (defined(MATLAB_MEX_FILE) || defined(OCTAVE_API_VERSION_NUMBER))
    mcx_matlab_flush();
#elif defined(PYBIND11_VERSION_MAJOR)
    mcx_python_flush();
#else
    fflush(cfg->flog);
#endif
}

/**
 * @brief Error reporting function
 *
 * @param[in] id: a single integer for the types of the error
 * @param[in] msg: the error message string
 * @param[in] file: the unit file name where this error is raised
 * @param[in] linenum: the line number in the file where this error is raised
 */

void mcx_error(const int id, const char* msg, const char* file, const int linenum) {
#ifdef MCX_CONTAINER
    mcx_throw_exception(id, msg, file, linenum);
#else
    MCX_FPRINTF(stdout, S_RED "\nMCX ERROR(%d):%s in unit %s:%d\n" S_RESET, id, msg, file, linenum);

    if (id == -MCX_CUDA_ERROR_LAUNCH_FAILED) {
        MCX_FPRINTF(stdout, S_RED "MCX is terminated by your graphics driver. If you use windows, \n\
please modify TdrDelay value in the registry. Please checkout FAQ #1 for more details:\n\
URL: https://mcx.space/wiki/index.cgi?Doc/FAQ\n" S_RESET);
    }

    exit(id);
#endif
}

/**
 * @brief Function to recursively create output folder
 *
 * Source: https://stackoverflow.com/questions/2336242/recursive-mkdir-system-call-on-unix
 * @param[in] dir_path: folder name to be created
 * @param[in] mode: mode of the created folder
 */

int mkpath(char* dir_path, int mode) {
    char* p = dir_path;
    p[strlen(p) + 1] = '\0';
    p[strlen(p)] = pathsep;

    for (p = strchr(dir_path + 1, pathsep); p; p = strchr(p + 1, pathsep)) {
        *p = '\0';

        if (mkdir(dir_path, mode) == -1) {
            if (errno != EEXIST) {
                *p = pathsep;
                return -1;
            }
        }

        *p = pathsep;
    }

    if (dir_path[strlen(dir_path) - 1] == pathsep) { /* p is NULL after the loop */
        dir_path[strlen(dir_path) - 1] = '\0';
    }

    return 0;
}

/**
 * @brief Function to raise a CUDA error
 *
 * @param[in] ret: CUDA function return value, non-zero means an error
 */

void mcx_assert(int ret) {
    if (!ret) {
        MCX_ERROR(-1, "assert error");  /* ret is 0 here, which would exit as a success */
    }
}




#ifndef MCX_CONTAINER

/**
 * @brief Read simulation settings from a configuration file (.inp or .json)
 *
 * @param[in] fname: the name of the input file (.inp or .json)
 * @param[in] cfg: simulation configuration
 */

void mcx_readconfig(char* fname, Config* cfg) {
    if (fname[0] == 0) {
        mcx_loadconfig(stdin, cfg);
    } else {
        FILE* fp = fopen(fname, "rt");

        if (fp == NULL && fname[0] != '{') {
            MCX_ERROR(-2, "can not load the specified config file");
        }

        if (strstr(fname, ".json") != NULL || fname[0] == '{') {
            char* jbuf;
            int len;

            if (fp != NULL) {
                fclose(fp);
                fp = fopen(fname, "rb");
                fseek (fp, 0, SEEK_END);
                len = ftell(fp) + 1;
                jbuf = (char*)malloc(len);
                rewind(fp);

                if (fread(jbuf, len - 1, 1, fp) != 1) {
                    MCX_ERROR(-2, "reading input file is terminated");
                }

                jbuf[len - 1] = '\0';
            } else {
                jbuf = fname;
            }

            mcx_parsejson(jbuf, cfg);

            if (fp != NULL) {
                free(jbuf);
            }
        } else {
            mcx_loadconfig(fp, cfg);
        }

        if (fp != NULL) {
            fclose(fp);
        }

        if (cfg->session[0] == '\0') {
            strncpy(cfg->session, fname, MAX_SESSION_LENGTH - 1);
        }
    }

    if (cfg->rootpath[0] != '\0') {
        struct stat st = {0};

        if (stat((const char*)cfg->rootpath, &st) == -1) {
            if (mkpath(cfg->rootpath, 0755)) {
                MCX_ERROR(-9, "can not create output folder");
            }
        }
    }
}

/**
 * @brief Write simulation settings to an inp file
 *
 * @param[in] fname: the name of the output file
 * @param[in] cfg: simulation configuration
 */

void mcx_writeconfig(char* fname, Config* cfg) {
    if (fname[0] == 0) {
        mcx_saveconfig(stdout, cfg);
    } else {
        FILE* fp = fopen(fname, "wt");

        if (fp == NULL) {
            MCX_ERROR(-2, "can not write to the specified config file");
        }

        mcx_saveconfig(fp, cfg);
        fclose(fp);
    }
}

#endif

/**
 * @brief Preprocess user input and prepare the cfg data structure
 *
 * This function preprocess the user input and prepare the domain for the simulation.
 * It loads the media index array from file, add detector masks for easy detection, and
 * check inconsistency between the user specified inputs.
 *
 * @param[in] cfg: simulation configuration
 */

void mcx_preprocess(Config* cfg) {
    int isbcdet = 0;

    /* the optical properties the kernel divides by and takes logarithms of: a
       refractive index of nought (a "1.37" written as a string reads as 0) or
       an infinite scattering coefficient has every photon step forever */
    for (uint i = 0; i < cfg->medianum; i++) {
        if (!isfinite(cfg->prop[i].mua) || !isfinite(cfg->prop[i].mus) || !isfinite(cfg->prop[i].g) || !isfinite(cfg->prop[i].n) ||
                cfg->prop[i].mua < 0.f || cfg->prop[i].mus < 0.f || cfg->prop[i].n <= 0.f || fabsf(cfg->prop[i].g) > 1.f) {
            char msg[MAX_PATH_LENGTH];
            snprintf(msg, MAX_PATH_LENGTH, "medium %u: mua and mus must be finite and non-negative, g within [-1,1], and n positive (got %g %g %g %g)",
                     i, cfg->prop[i].mua, cfg->prop[i].mus, cfg->prop[i].g, cfg->prop[i].n);
            MCX_ERROR(-1, msg);
        }
    }

    /* the voxel size scales every step; "-u abc" reads as 0 and "-u inf" as an
       infinite one, and either leaves the photons stepping in place.  Below
       0.1 um -- smaller than a wavelength, where photon transport does not
       apply -- a photon held by total internal reflection in a clear medium
       takes so many steps to reach the end of the time window that the run
       never finishes */
    if (!isfinite(cfg->unitinmm) || cfg->unitinmm < 1e-4f) {
        MCX_ERROR(-1, "the voxel size (-u/--unitinmm, Domain.LengthUnit) must be a finite number of at least 1e-4 mm");
    }

    /* a photon is launched with weight 1 and relaunched while its weight is at
       or below the roulette threshold: one of 1 or more relaunches it forever */
    if (!isfinite(cfg->minenergy) || cfg->minenergy >= 1.f) {
        MCX_ERROR(-1, "the Russian roulette threshold (-e/--minenergy, Session.MinEnergy) must be below 1");
    }

    /* the device workloads are normalized by their sum to split the photons */
    for (uint i = 0; i < MAX_DEVICE; i++) {
        if (!isfinite(cfg->workload[i]) || cfg->workload[i] < 0.f) {
            MCX_ERROR(-1, "the device workloads (-W/--workload) must be finite and non-negative");
        }
    }

    /* SrcNum counts the patterns of a pattern source; the output is sized by
       it only for those (mcx_run_simulation's dimxyz), while saving and the
       kernel's deposit loop use it for every source -- reading and writing
       SrcNum times the field for any other source type given one */
    if (cfg->srctype != MCX_SRC_PATTERN && cfg->srctype != MCX_SRC_PATTERN3D) {
        cfg->srcnum = 1;
    }

    double tmp = sqrt(cfg->srcdir.x * cfg->srcdir.x + cfg->srcdir.y * cfg->srcdir.y + cfg->srcdir.z * cfg->srcdir.z);

    if (tmp < EPS) {
        MCX_ERROR(-4, "source initial direction vector can not have a length of 0");
    }

    tmp = 1.f / tmp;
    cfg->srcdir.x *= tmp;
    cfg->srcdir.y *= tmp;
    cfg->srcdir.z *= tmp;

    if (cfg->debuglevel & MCX_DEBUG_MOVE_ONLY) {
        cfg->issave2pt = 0;
        cfg->issavedet = 0;
    }

    if ((cfg->outputtype == otJacobian || cfg->outputtype == otWP || cfg->outputtype == otDCS || cfg->outputtype == otRF || cfg->outputtype == otRFmus || cfg->outputtype == otWLTOF || cfg->outputtype == otWPTOF)
            && cfg->seed != SEED_FROM_FILE && !(cfg->outputtype == otRF && cfg->omega > 0.f)) {
        MCX_ERROR(-6, "Jacobian output is only valid in the reply mode. Please define cfg.seed");
    }

    /**
     * Append detectors as reversed sources for adjoint/srcid=-2 mode.
     * In the mex container (mcxlab/pmcx), this is handled in the host wrapper
     * before mcx_validatecfg is called, so we skip it here to avoid double-appending.
     */
#ifndef MCX_CONTAINER

    if ((MCX_IS_ADJOINT_TYPE(cfg->outputtype) || cfg->srcid == -2) && cfg->seed != SEED_FROM_FILE && cfg->detnum > 0 && cfg->detdir != NULL) {
        unsigned int origextrasrclen = cfg->extrasrclen;

        cfg->srcdata = (ExtraSrc*)realloc(cfg->srcdata, (cfg->extrasrclen + cfg->detnum) * sizeof(ExtraSrc));
        memset(cfg->srcdata + cfg->extrasrclen, 0, cfg->detnum * sizeof(ExtraSrc));

        for (unsigned int i = 0; i < cfg->detnum; i++) {
            cfg->srcdata[origextrasrclen + i].srcpos.x = cfg->detpos[i].x;
            cfg->srcdata[origextrasrclen + i].srcpos.y = cfg->detpos[i].y;
            cfg->srcdata[origextrasrclen + i].srcpos.z = cfg->detpos[i].z;
            cfg->srcdata[origextrasrclen + i].srcpos.w = 1.f;
            cfg->srcdata[origextrasrclen + i].srcdir   = cfg->detdir[i];
            cfg->srcdata[origextrasrclen + i].srcparam1.x = cfg->detpos[i].w; /**< detector radius stored in srcparam1.x for disk source */
            cfg->srcdata[origextrasrclen + i].srcparam1.y = 0.f;
            cfg->srcdata[origextrasrclen + i].srcparam1.z = 0.f;
            cfg->srcdata[origextrasrclen + i].srcparam1.w = 0.f;
            /* srcparam2 is left zeroed; .z/.w used for precomputed voxel idx, filled later */
        }

        cfg->extrasrclen += cfg->detnum;

        if (MCX_IS_ADJOINT_TYPE(cfg->outputtype)) {
            cfg->srcid = -1;
        }
    }

#endif

    /* the Jacobian channels (Optode.SDMap/cfg.sdmap) index the original sources and the detectors */
    if (cfg->sdmap && MCX_IS_ADJOINT_TYPE(cfg->outputtype) && cfg->seed != SEED_FROM_FILE && cfg->detnum > 0 && cfg->detdir != NULL) {
        /* mcxlab/pmcx append the detectors as adjoint sources after this function */
#ifdef MCX_CONTAINER
        unsigned int Ns = cfg->extrasrclen + 1;
#else
        unsigned int Ns = cfg->extrasrclen + 1 - cfg->detnum;
#endif

        for (unsigned int i = 0; i < cfg->sdmaplen; i++) {
            if (cfg->sdmap[i << 1] >= Ns || cfg->sdmap[(i << 1) + 1] >= cfg->detnum) {
                MCX_ERROR(-6, "cfg.sdmap/Optode.SDMap contains a source or detector index out of range (both start from 1)");
            }
        }
    }

    if (cfg->outputtype == otRF && cfg->seed != SEED_FROM_FILE && cfg->omega == 0.f) {
        MCX_ERROR(-6, "You must set cfg.omega (=2*pi*freq) to use outputtype 'rf' in forward mode");
    }


    // if neither trajectory or polarization is enabled, disable istrajstokes flag
    if (!(cfg->debuglevel & (MCX_DEBUG_MOVE | MCX_DEBUG_MOVE_ONLY)) || !((cfg->mediabyte <= 4) && (cfg->polmedianum > 0))) {
        cfg->istrajstokes = 0;
    }

    for (int i = 0; i < 6; i++)
        if (cfg->bc[i] && mcx_lookupindex(cfg->bc + i, boundarycond)) {
            MCX_ERROR(-4, "unknown boundary condition specifier");
        }

    for (int i = 6; i < 12; i++) {
        if (cfg->bc[i] && mcx_lookupindex(cfg->bc + i, boundarydetflag)) {
            MCX_ERROR(-4, "unknown boundary detection flags");
        }

        if (cfg->bc[i]) {
            isbcdet = 1;
        }
    }

    if (cfg->vol && cfg->polprop) {
        if (!(cfg->mediabyte <= 4)) {
            MCX_ERROR(-1, "Unsupported media format");
        }

        if (cfg->medianum != cfg->polmedianum + 1) {
            MCX_ERROR(-6, "number of particle types does not match number of media");
        }

        if (cfg->lambda == 0.f) {
            MCX_ERROR(-1, "you must specify light wavelength lambda to run polarized photon simulation");
        }

        if (cfg->srciquv.x < 0.f) {
            MCX_ERROR(-4, "initial total light intensity must not be negative");
        }

        if (cfg->srciquv.y < -1.f || cfg->srciquv.y > 1.f || cfg->srciquv.z < -1.f || cfg->srciquv.z > 1.f || cfg->srciquv.w < -1.f || cfg->srciquv.w > 1.f) {
            MCX_ERROR(-4, "initial Q, U and V must be floating-point numbers between -1 and 1");
        }

        mcx_prep_polarized(cfg); // cfg->medianum will be updated
    }

    if (cfg->medianum == 0) {
        MCX_ERROR(-4, "you must define the 'prop' field in the input structure");
    }

    if (cfg->dim.x == 0 || cfg->dim.y == 0 || cfg->dim.z == 0) {
        MCX_ERROR(-4, "the 'vol' field in the input structure can not be empty");
    }

    if ((cfg->srctype == MCX_SRC_PATTERN || cfg->srctype == MCX_SRC_PATTERN3D) && cfg->srcpattern == NULL) {
        MCX_ERROR(-4, "the 'srcpattern' field can not be empty when your 'srctype' is 'pattern'");
    }

    /* a single pattern weighs each launch by its pixel; the kernel retries a zero-weight launch
       until it draws a non-zero pixel, so a sampled area without one never finishes */
    if ((cfg->srctype == MCX_SRC_PATTERN || cfg->srctype == MCX_SRC_PATTERN3D) && cfg->srcnum <= 1) {
        size_t npix = (cfg->srctype == MCX_SRC_PATTERN) ? (size_t)MAX((int)cfg->srcparam1.w, 0) * (size_t)MAX((int)cfg->srcparam2.w, 0) :
                      (size_t)MAX((int)cfg->srcparam1.x, 0) * (size_t)MAX((int)cfg->srcparam1.y, 0) * (size_t)MAX((int)cfg->srcparam1.z, 0);
        float w0 = (cfg->srcpos.w == 0.f) ? 1.f : cfg->srcpos.w, minw = MAX(cfg->minenergy, 0.f);
        size_t i;

        for (i = 0; i < npix && fabsf(cfg->srcpattern[i] * w0) <= minw; i++);

        if (i == npix) {
            MCX_ERROR(-4, "the source pattern has no non-zero value in the area that Param1/Param2 sample");
        }
    }

    if (cfg->steps.x != 1.f && cfg->unitinmm == 1.f) {
        cfg->unitinmm = cfg->steps.x;
    }

    if (cfg->unitinmm != 1.f) {
        cfg->steps.x = cfg->unitinmm;
        cfg->steps.y = cfg->unitinmm;
        cfg->steps.z = cfg->unitinmm;

        for (int i = 1; i < cfg->medianum; i++) {
            cfg->prop[i].mus *= cfg->unitinmm;
            cfg->prop[i].mua *= cfg->unitinmm;
        }
    }

    if (cfg->isrowmajor) {
        /*from here on, the array is always col-major*/
        if (cfg->mediabyte == MEDIA_2LABEL_SPLIT) {
            mcx_convertrow2col64((size_t*) (cfg->vol), &(cfg->dim));
        } else if (cfg->mediabyte == MEDIA_ASGN_F2H) {
            mcx_convertrow2col(cfg->vol, &(cfg->dim));
            mcx_convertrow2col(cfg->vol + cfg->dim.x * cfg->dim.y * cfg->dim.z, &(cfg->dim));
        } else {
            mcx_convertrow2col(cfg->vol, &(cfg->dim));
        }

        cfg->isrowmajor = 0;
    }

    if (cfg->issavedet && cfg->detnum == 0 && isbcdet == 0) {
        cfg->issavedet = 0;
    }

    if (cfg->issavedet == 0) {
        cfg->issaveexit = 0;
        cfg->ismomentum = 0;

        if (cfg->seed != SEED_FROM_FILE) {
            cfg->savedetflag = 0;
        }
    }

    if (cfg->respin == 0) {
        MCX_ERROR(-1, "respin number can not be 0, check your -r/--repeat input or cfg.respin value");
    }

    if (cfg->seed == SEED_FROM_FILE && cfg->seedfile[0]) {
        if (cfg->respin > 1 || cfg->respin < 0) {
            cfg->respin = 1;
            fprintf(stderr, S_RED "WARNING: respin is disabled in the replay mode\n" S_RESET);
        }
    }

    if (cfg->replaydet > (int)cfg->detnum) {
        MCX_ERROR(-4, "replay detector ID exceeds the maximum detector number");
    }

    if (cfg->replaydet == -1 && cfg->detnum == 1) {
        cfg->replaydet = 1;
    }

    if (cfg->medianum) {
        for (int i = 0; i < cfg->medianum; i++) {
            if (cfg->prop[i].mus == 0.f) {
                cfg->prop[i].mus = EPS;
                cfg->prop[i].g = 1.f;
            }
        }
    }

    if (cfg->srcpos.w == 0.f) {
        cfg->srcpos.w = 1.f;
    }

    if (cfg->extrasrclen) {
        if (cfg->srcnum > 1) {
            MCX_ERROR(-4, "simulating multiple sources currently can not be used with photon-sharing");
        }

        if (cfg->srcid > (int)cfg->extrasrclen + 1) {
            MCX_ERROR(-4, "srcid exceeds total defined source count");
        }

        for (int i = 0; i < cfg->extrasrclen; i++) {
            if (cfg->srcdata[i].srcpos.w == 0.f) {
                cfg->srcdata[i].srcpos.w = 1.f;
            }
        }
    }

    if (cfg->vol) {
        unsigned int dimxyz = cfg->dim.x * cfg->dim.y * cfg->dim.z;

        if (cfg->mediabyte <= 4) {
            unsigned int maxlabel = 0;

            for (uint i = 0; i < dimxyz; i++) {
                maxlabel = MAX(maxlabel, (cfg->vol[i] & MED_MASK));
            }

            if (cfg->medianum <= maxlabel) {
                MCX_ERROR(-4, "input media optical properties are less than the labels in the volume");
            }
        } else if (cfg->mediabyte == MEDIA_2LABEL_SPLIT) {
            unsigned char* val = (unsigned char*)(cfg->vol);
            unsigned int* newvol = (unsigned int*)malloc(dimxyz << 3);
            union {
                unsigned char c[8];
                unsigned int  i[2];
            } b2u;

            for (int i = 0; i < dimxyz; i++) {
                if (val[i << 3] >= cfg->medianum || val[(i << 3) + 1] >= cfg->medianum) { /* the lower and upper labels index the media */
                    free(newvol);
                    MCX_ERROR(-4, "input media optical properties are less than the labels in the volume");
                }

                b2u.c[2] = val[(i << 3) + 5]; // encoding normal vector nx, ny, nz
                b2u.c[1] = val[(i << 3) + 6];
                b2u.c[0] = val[(i << 3) + 7];

                b2u.c[5] = val[(i << 3) + 2]; // encoding reference point px, py, pz
                b2u.c[4] = val[(i << 3) + 3];
                b2u.c[3] = val[(i << 3) + 4];

                b2u.c[7] = val[(i << 3)]; // lower label and upper label
                b2u.c[6] = val[(i << 3) + 1];

                newvol[i] = b2u.i[1]; // first half: high 4 byte, second half: low 4 bytes
                newvol[i + dimxyz] = b2u.i[0];
            }

            memcpy(cfg->vol, newvol, (dimxyz << 3));
            free(newvol);
        }
    }

    // for all point sources, precompute launch voxel index and media value and store those in srcparam2.z/.w internally
    if (cfg->srctype <= MCX_SRC_CONE || cfg->srctype == MCX_SRC_ARCSINE || cfg->srctype == MCX_SRC_ZGAUSSIAN) {
        if (cfg->srcpos.x < 0.f || cfg->srcpos.y < 0.f || cfg->srcpos.z < 0.f || cfg->srcpos.x >= cfg->dim.x || cfg->srcpos.y >= cfg->dim.y || cfg->srcpos.z >= cfg->dim.z) {
            *((uint*)&cfg->srcparam2.z) = 0;
            *((uint*)&cfg->srcparam2.w) = 0;
        } else {
            uint idx1dorig = ((int)(floorf(cfg->srcpos.z)) * (cfg->dim.y * cfg->dim.x) + (int)(floorf(cfg->srcpos.y)) * cfg->dim.x + (int)(floorf(cfg->srcpos.x)));
            *((uint*)&cfg->srcparam2.z) = idx1dorig;
            *((uint*)&cfg->srcparam2.w) = (cfg->vol[idx1dorig] & MED_MASK);
        }

        if (cfg->extrasrclen) {
            for (int i = 0; i < cfg->extrasrclen; i++) {
                if (cfg->srcdata[i].srcpos.x < 0.f || cfg->srcdata[i].srcpos.y < 0.f || cfg->srcdata[i].srcpos.z < 0.f || cfg->srcdata[i].srcpos.x >= cfg->dim.x || cfg->srcdata[i].srcpos.y >= cfg->dim.y || cfg->srcdata[i].srcpos.z >= cfg->dim.z) {
                    *((uint*)&cfg->srcdata[i].srcparam2.z) = 0;
                    *((uint*)&cfg->srcdata[i].srcparam2.w) = 0;
                } else {
                    uint idx1dorig = ((int)(floorf(cfg->srcdata[i].srcpos.z)) * (cfg->dim.y * cfg->dim.x) + (int)(floorf(cfg->srcdata[i].srcpos.y)) * cfg->dim.x + (int)(floorf(cfg->srcdata[i].srcpos.x)));
                    *((uint*)&cfg->srcdata[i].srcparam2.z) = idx1dorig;
                    *((uint*)&cfg->srcdata[i].srcparam2.w) = (cfg->vol[idx1dorig] & MED_MASK);
                }
            }
        }
    }

    if (cfg->issavedet) {
        mcx_maskdet(cfg);
    }

    /* a 0/1 mask: '\0' marks the unused devices; a device name pattern ("4070") stays as is */
    if (!mcx_isdevicename(cfg->deviceid)) {
        for (int i = 0; i < MAX_DEVICE; i++)
            if (cfg->deviceid[i] == '0') {
                cfg->deviceid[i] = '\0';
            }
    }

    if ((cfg->mediabyte == MEDIA_AS_F2H || cfg->mediabyte == MEDIA_MUA_FLOAT || cfg->mediabyte == MEDIA_AS_HALF) && cfg->medianum < 2) {
        MCX_ERROR(-4, "the 'prop' field must contain at least 2 rows for the requested media format");
    }

    if ((cfg->mediabyte == MEDIA_ASGN_BYTE || cfg->mediabyte == MEDIA_AS_SHORT) && cfg->medianum < 3) {
        MCX_ERROR(-4, "the 'prop' field must contain at least 3 rows for the requested media format");
    }

    if (cfg->ismomentum) {
        cfg->savedetflag = SET_SAVE_MOM(cfg->savedetflag);
    }

    if (cfg->issaveexit) {
        cfg->savedetflag = SET_SAVE_PEXIT(cfg->savedetflag);
        cfg->savedetflag = SET_SAVE_VEXIT(cfg->savedetflag);
    }

    if (cfg->polmedianum) {
        cfg->savedetflag = SET_SAVE_PPATH(cfg->savedetflag);
        cfg->savedetflag = SET_SAVE_VEXIT(cfg->savedetflag);
        cfg->savedetflag = SET_SAVE_W0(cfg->savedetflag);
        cfg->savedetflag = SET_SAVE_IQUV(cfg->savedetflag);
    } else {
        cfg->savedetflag = UNSET_SAVE_IQUV(cfg->savedetflag);
    }

    if (cfg->issavedet && cfg->savedetflag == 0) {
        cfg->savedetflag = 0x5;
    }

    /** the continuous-property formats have no tissue label to sort the per-medium data by */
    if ((cfg->mediabyte >= 100 || cfg->mediabyte == MEDIA_ASGN_F2H) && cfg->savedetflag) {
        cfg->savedetflag = UNSET_SAVE_NSCAT(cfg->savedetflag);
        cfg->savedetflag = UNSET_SAVE_PPATH(cfg->savedetflag);
        cfg->savedetflag = UNSET_SAVE_MOM(cfg->savedetflag);
        cfg->savedetflag = UNSET_SAVE_IQUV(cfg->savedetflag);
    }

    if (cfg->issaveref > 1) {
        if (cfg->issavedet == 0) {
            MCX_ERROR(-4, "you must have at least two outputs if issaveref is greater than 1");
        }

        if (cfg->dim.x * cfg->dim.y * cfg->dim.z > cfg->maxdetphoton) {
            MCX_FPRINTF(cfg->flog, "you must set --maxdetphoton larger than the total size of the voxels when --issaveref is greater than 1; autocorrecting ...\n");
            cfg->maxdetphoton = cfg->dim.x * cfg->dim.y * cfg->dim.z;
        }

        cfg->savedetflag = 0x5;
    }
}

/**
 * @brief Preprocess media to prepare polarized photon simulation
 *
 * This function precompute the scattering coefficent and smatrix for
 * different sphere-medium combinations.
 *
 * @param[in] cfg: simulation configuration
 */

void mcx_prep_polarized(Config* cfg) {
    /* precompute cosine of discretized scattering angles */
    double* mu = (double*)malloc(NANGLES * sizeof(double));

    for (int i = 0; i < NANGLES; i++) {
        mu[i] = cos(ONE_PI * i / (NANGLES - 1));
    }

    cfg->smatrix = (float4*)malloc(cfg->polmedianum * NANGLES * sizeof(float4));
    Medium* prop = cfg->prop;
    POLMedium* polprop = cfg->polprop;

    for (int i = 0; i < cfg->polmedianum; i++) {
        prop[i + 1].mua = polprop[i].mua;
        prop[i + 1].n = polprop[i].nmed;

        /* for (i-1)th sphere(r, rho, nsph)-background medium(nmed) combination, compute mus and s-matrix */
        double x, A, qsca, g;
        x = TWO_PI * polprop[i].r * polprop[i].nmed / (cfg->lambda * 1e-3); // size parameter (unitless)
        A = ONE_PI * polprop[i].r * polprop[i].r;                     // cross-sectional area in micron^2
        Mie(x, polprop[i].nsph / polprop[i].nmed, mu, cfg->smatrix + i * NANGLES, &qsca, &g);

        if (prop[i + 1].mus > EPS) {
            float target_mus = prop[i + 1].mus; // achieve target mus

            if (prop[i + 1].g < 1.f - EPS) {
                float target_musp = prop[i + 1].mus * (1.0f - prop[i + 1].g); // achieve target mus(1-g)
                target_mus = target_musp / (1.0 - g);
            }

            polprop[i].rho = target_mus / qsca / A * 1e-3;
        }

        /* compute scattering coefficient (in mm^-1) */
        prop[i + 1].mus = qsca * A * polprop[i].rho * 1e3;

        /* store anisotropy g (not used in polarized MCX simulation) */
        prop[i + 1].g = g;
    }

    free(mu);
}

#ifndef MCX_CONTAINER

/**
 * @brief Preprocess user input and prepare the volumetric domain for simulation
 *
 * This function preprocess the user input and prepare the domain for the simulation.
 * It loads the media index array from file, add detector masks for easy detection, and
 * check inconsistency between the user specified inputs.
 *
 * @param[in] filename: the name of the output file
 * @param[in] cfg: simulation configuration
 */

void mcx_prepdomain(char* filename, Config* cfg) {
    if (filename[0] || cfg->vol) {
        if (cfg->vol == NULL) {
            mcx_loadvolume(filename, cfg, 0);

            if (cfg->shapedata && strstr(cfg->shapedata, ":") != NULL) {
                int status;

                if (cfg->mediabyte > 4) {
                    MCX_ERROR(-10, "rasterization of shapes must be used with label-based mediatype");
                }

                Grid3D grid = {&(cfg->vol), &(cfg->dim), {1.f, 1.f, 1.f}, cfg->isrowmajor};

                if (cfg->issrcfrom0) {
                    memset(&(grid.orig.x), 0, sizeof(float3));
                }

                status = mcx_parse_shapestring(&grid, cfg->shapedata);

                if (status) {
                    MCX_ERROR(status, mcx_last_shapeerror());
                }
            }
        }

        if (cfg->isdumpjson == 2) { /* dump the inputs before mcx_preprocess, whether the volume came from a file or the JSON input */
            mcx_savejdata(cfg->jsonfile, cfg);
            exit(0);
        }
    } else {
        MCX_ERROR(-4, "one must specify a binary volume file in order to run the simulation");
    }

    if (cfg->seed == SEED_FROM_FILE && cfg->seedfile[0]) {
        if (strstr(cfg->seedfile, ".jdt") != NULL || strstr(cfg->seedfile, ".jdat") != NULL || strstr(cfg->seedfile, ".jdb") != NULL) {
            mcx_loadseedjdat(cfg->seedfile, cfg);
        } else {
            mcx_loadseedfile(cfg);
        }
    }

    if (cfg->isdumpjson == 3) {
        mcx_preprocess(cfg);
        mcx_savejdata(cfg->jsonfile, cfg);
        exit(0);
    }
}

/**
 * @brief Load user inputs from a .inp input file
 *
 * This function loads user input from a simple text input format in a .inp extension
 *
 * @param[in] in: file handle to the .inp file
 * @param[in] cfg: simulation configuration
 */

void mcx_loadconfig(FILE* in, Config* cfg) {
    uint i, gates, itmp;
    size_t count;
    float dtmp;
    char filename[MAX_PATH_LENGTH] = {'\0'}, comment[MAX_FULL_PATH], strtypestr[MAX_FULL_PATH] = {'\0'}, *comm;

    if (in == stdin) {
        fprintf(stdout, "Please specify the total number of photons: [1000000]\n\t");
    }

    MCX_ASSERT(fscanf(in, "%ld", &(count) ) == 1);

    if (cfg->nphoton == 0) {
        cfg->nphoton = count;
    }

    comm = fgets(comment, MAX_PATH_LENGTH, in);

    if (in == stdin) {
        fprintf(stdout, "%ld\nPlease specify the random number generator seed: [1234567]\n\t", cfg->nphoton);
    }

    if (cfg->seed == 0) {
        MCX_ASSERT(fscanf(in, "%d", &(cfg->seed) ) == 1);
    } else {
        MCX_ASSERT(fscanf(in, "%u", &itmp ) == 1);
    }

    comm = fgets(comment, MAX_PATH_LENGTH, in);

    if (in == stdin) {
        fprintf(stdout, "%d\nPlease specify the position of the source (in grid unit): [10 10 5]\n\t", cfg->seed);
    }

    MCX_ASSERT(fscanf(in, "%f %f %f", &(cfg->srcpos.x), &(cfg->srcpos.y), &(cfg->srcpos.z) ) == 3);
    comm = fgets(comment, MAX_PATH_LENGTH, in);

    if (cfg->issrcfrom0 == 0 && comm != NULL && sscanf(comm, "%u", &itmp) == 1) {
        cfg->issrcfrom0 = itmp;
    }

    if (in == stdin)
        fprintf(stdout, "%f %f %f\nPlease specify the normal direction of the source fiber: [0 0 1]\n\t",
                cfg->srcpos.x, cfg->srcpos.y, cfg->srcpos.z);

    if (!cfg->issrcfrom0) {
        cfg->srcpos.x--;
        cfg->srcpos.y--;
        cfg->srcpos.z--; /*convert to C index, grid center*/
    }

    MCX_ASSERT(fscanf(in, "%f %f %f", &(cfg->srcdir.x), &(cfg->srcdir.y), &(cfg->srcdir.z) ) == 3);
    comm = fgets(comment, MAX_PATH_LENGTH, in);

    if (comm != NULL && sscanf(comm, "%f", &dtmp) == 1) {
        cfg->srcdir.w = dtmp;
    }

    if (in == stdin)
        fprintf(stdout, "%f %f %f %f\nPlease specify the time gates (format: start end step) in seconds [0.0 1e-9 1e-10]\n\t",
                cfg->srcdir.x, cfg->srcdir.y, cfg->srcdir.z, cfg->srcdir.w);

    MCX_ASSERT(fscanf(in, "%f %f %f", &(cfg->tstart), &(cfg->tend), &(cfg->tstep) ) == 3);
    comm = fgets(comment, MAX_PATH_LENGTH, in);

    if (in == stdin)
        fprintf(stdout, "%f %f %f\nPlease specify the path to the volume binary file:\n\t",
                cfg->tstart, cfg->tend, cfg->tstep);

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

    MCX_ASSERT(fscanf(in, "%1023s", filename) == 1);

    if (cfg->rootpath[0]) {
#ifdef WIN32
        sprintf(comment, "%s\\%s", cfg->rootpath, filename);
#else
        sprintf(comment, "%s/%s", cfg->rootpath, filename);
#endif
        strncpy(filename, comment, MAX_FULL_PATH - 1);
    }

    comm = fgets(comment, MAX_PATH_LENGTH, in);

    if (in == stdin) {
        fprintf(stdout, "%s\nPlease specify the x voxel size (in mm), x dimension, min and max x-index [1.0 100 1 100]:\n\t", filename);
    }

    MCX_ASSERT(fscanf(in, "%f %u %u %u", &(cfg->steps.x), &(cfg->dim.x), &(cfg->crop0.x), &(cfg->crop1.x)) == 4);
    comm = fgets(comment, MAX_PATH_LENGTH, in);

    if (in == stdin)
        fprintf(stdout, "%f %d %d %d\nPlease specify the y voxel size (in mm), y dimension, min and max y-index [1.0 100 1 100]:\n\t",
                cfg->steps.x, cfg->dim.x, cfg->crop0.x, cfg->crop1.x);

    MCX_ASSERT(fscanf(in, "%f %u %u %u", &(cfg->steps.y), &(cfg->dim.y), &(cfg->crop0.y), &(cfg->crop1.y)) == 4);
    comm = fgets(comment, MAX_PATH_LENGTH, in);

    if (in == stdin)
        fprintf(stdout, "%f %d %d %d\nPlease specify the z voxel size (in mm), z dimension, min and max z-index [1.0 100 1 100]:\n\t",
                cfg->steps.y, cfg->dim.y, cfg->crop0.y, cfg->crop1.y);

    MCX_ASSERT(fscanf(in, "%f %u %u %u", &(cfg->steps.z), &(cfg->dim.z), &(cfg->crop0.z), &(cfg->crop1.z)) == 4);
    comm = fgets(comment, MAX_PATH_LENGTH, in);

    if (cfg->steps.x != cfg->steps.y || cfg->steps.y != cfg->steps.z) {
        MCX_ERROR(-9, "MCX currently does not support anisotropic voxels");
    }

    if (cfg->steps.x != 1.f && cfg->unitinmm == 1.f) {
        cfg->unitinmm = cfg->steps.x;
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
    } else {
        /*
           if -R is followed by a negative radius, mcx uses crop0/crop1 to set the cachebox
        */
        if (!cfg->issrcfrom0) {
            cfg->crop0.x--;
            cfg->crop0.y--;
            cfg->crop0.z--;  /*convert to C index*/
            cfg->crop1.x--;
            cfg->crop1.y--;
            cfg->crop1.z--;
        }
    }

    if (in == stdin)
        fprintf(stdout, "%f %d %d %d\nPlease specify the total types of media:\n\t",
                cfg->steps.z, cfg->dim.z, cfg->crop0.z, cfg->crop1.z);

    MCX_ASSERT(fscanf(in, "%u", &(cfg->medianum)) == 1);
    cfg->medianum++;
    comm = fgets(comment, MAX_PATH_LENGTH, in);

    if (in == stdin) {
        fprintf(stdout, "%d\n", cfg->medianum);
    }

    cfg->prop = (Medium*)malloc(sizeof(Medium) * cfg->medianum);
    cfg->prop[0].mua = 0.f; /*property 0 is already air*/
    cfg->prop[0].mus = 0.f;
    cfg->prop[0].g = 1.f;
    cfg->prop[0].n = 1.f;

    for (i = 1; i < cfg->medianum; i++) {
        if (in == stdin) {
            fprintf(stdout, "Please define medium #%d: mus(1/mm), anisotropy, mua(1/mm) and refractive index: [1.01 0.01 0.04 1.37]\n\t", i);
        }

        MCX_ASSERT(fscanf(in, "%f %f %f %f", &(cfg->prop[i].mus), &(cfg->prop[i].g), &(cfg->prop[i].mua), &(cfg->prop[i].n)) == 4);
        comm = fgets(comment, MAX_PATH_LENGTH, in);

        if (in == stdin) {
            fprintf(stdout, "%f %f %f %f\n", cfg->prop[i].mus, cfg->prop[i].g, cfg->prop[i].mua, cfg->prop[i].n);
        }
    }

    if (in == stdin) {
        fprintf(stdout, "Please specify the total number of detectors and fiber diameter (in grid unit):\n\t");
    }

    MCX_ASSERT(fscanf(in, "%u %f", &(cfg->detnum), &(cfg->detradius)) == 2);
    comm = fgets(comment, MAX_PATH_LENGTH, in);

    if (in == stdin) {
        fprintf(stdout, "%d %f\n", cfg->detnum, cfg->detradius);
    }

    if (cfg->medianum + cfg->detnum + (cfg->extrasrclen << 2) > MAX_PROP_AND_DETECTORS) {
        MCX_ERROR(-4, "input media types plus detector number plus additional sources exceeds the maximum total (4000)");
    }

    cfg->detpos = (float4*)malloc(sizeof(float4) * cfg->detnum);

    for (i = 0; i < cfg->detnum; i++) {
        if (in == stdin) {
            fprintf(stdout, "Please define detector #%d: x,y,z (in grid unit): [5 5 5 1]\n\t", i);
        }

        MCX_ASSERT(fscanf(in, "%f %f %f", &(cfg->detpos[i].x), &(cfg->detpos[i].y), &(cfg->detpos[i].z)) == 3);
        cfg->detpos[i].w = cfg->detradius;

        if (!cfg->issrcfrom0) {
            cfg->detpos[i].x--;
            cfg->detpos[i].y--;
            cfg->detpos[i].z--;  /*convert to C index*/
        }

        comm = fgets(comment, MAX_PATH_LENGTH, in);

        if (comm != NULL && sscanf(comm, "%f", &dtmp) == 1) {
            cfg->detpos[i].w = dtmp;
        }

        if (in == stdin) {
            fprintf(stdout, "%f %f %f\n", cfg->detpos[i].x, cfg->detpos[i].y, cfg->detpos[i].z);
        }
    }

    mcx_prepdomain(filename, cfg);
    cfg->his.maxmedia = cfg->medianum - 1; /*skip media 0*/
    cfg->his.detnum = cfg->detnum;
    cfg->his.srcnum = cfg->srcnum;
    cfg->his.savedetflag = cfg->savedetflag;
    cfg->his.totalsource = ((cfg->srcid <= 0) ? cfg->extrasrclen + 1 : 1);
    //cfg->his.colcount=2+(cfg->medianum-1)*(2+(cfg->ismomentum>0))+(cfg->issaveexit>0)*6; /*column count=maxmedia+2*/

    if (in == stdin) {
        fprintf(stdout, "Please specify the source type[pencil|cone|gaussian]:\n\t");
    }

    if (fscanf(in, "%32s", strtypestr) == 1 && strtypestr[0]) {
        int srctype = mcx_keylookup(strtypestr, srctypeid);

        if (srctype == -1) {
            MCX_ERROR(-6, "the specified source type is not supported");
        }

        if (srctype >= 0) {
            comm = fgets(comment, MAX_PATH_LENGTH, in);
            cfg->srctype = srctype;

            if (in == stdin) {
                fprintf(stdout, "Please specify the source parameters set 1 (4 floating-points):\n\t");
            }

            mcx_assert(fscanf(in, "%f %f %f %f", &(cfg->srcparam1.x),
                              &(cfg->srcparam1.y), &(cfg->srcparam1.z), &(cfg->srcparam1.w)) == 4);

            if (in == stdin) {
                fprintf(stdout, "Please specify the source parameters set 2 (4 floating-points):\n\t");
            }

            mcx_assert(fscanf(in, "%f %f %f %f", &(cfg->srcparam2.x),
                              &(cfg->srcparam2.y), &(cfg->srcparam2.z), &(cfg->srcparam2.w)) == 4);

            if (cfg->srctype == MCX_SRC_PATTERN && cfg->srcparam1.w * cfg->srcparam2.w > 0) {
                char patternfile[MAX_PATH_LENGTH];
                FILE* fp;

                if (cfg->srcpattern) {
                    free(cfg->srcpattern);
                }

                cfg->srcpattern = (float*)calloc((cfg->srcparam1.w * cfg->srcparam2.w * cfg->srcnum), sizeof(float));
                MCX_ASSERT(fscanf(in, "%1023s", patternfile) == 1);
                fp = fopen(patternfile, "rb");

                if (fp == NULL) {
                    MCX_ERROR(-6, "pattern file can not be opened");
                }

                MCX_ASSERT(fread(cfg->srcpattern, cfg->srcparam1.w * cfg->srcparam2.w * cfg->srcnum, sizeof(float), fp) == sizeof(float));
                fclose(fp);
            } else if (cfg->srctype == MCX_SRC_PATTERN3D && cfg->srcparam1.x * cfg->srcparam1.y * cfg->srcparam1.z > 0) {
                char patternfile[MAX_PATH_LENGTH];
                FILE* fp;

                if (cfg->srcpattern) {
                    free(cfg->srcpattern);
                }

                cfg->srcpattern = (float*)calloc((int)(cfg->srcparam1.x * cfg->srcparam1.y * cfg->srcparam1.z * cfg->srcnum), sizeof(float));
                MCX_ASSERT(fscanf(in, "%1023s", patternfile) == 1);
                fp = fopen(patternfile, "rb");

                if (fp == NULL) {
                    MCX_ERROR(-6, "pattern file can not be opened");
                }

                MCX_ASSERT(fread(cfg->srcpattern, cfg->srcparam1.x * cfg->srcparam1.y * cfg->srcparam1.z * cfg->srcnum, sizeof(float), fp) == sizeof(float));
                fclose(fp);
            }
        } else {
            return;
        }
    } else {
        return;
    }
}

#ifndef MCX_CONTAINER
#endif


/**
 * @brief Save simulation settings to an inp file
 *
 * @param[in] out: handle to the output file
 * @param[in] cfg: simulation configuration
 */

void mcx_saveconfig(FILE* out, Config* cfg) {
    uint i;

    fprintf(out, "%ld\n", (cfg->nphoton) );
    fprintf(out, "%d\n", (cfg->seed) );
    fprintf(out, "%f %f %f\n", (cfg->srcpos.x), (cfg->srcpos.y), (cfg->srcpos.z) );
    fprintf(out, "%f %f %f\n", (cfg->srcdir.x), (cfg->srcdir.y), (cfg->srcdir.z) );
    fprintf(out, "%e %e %e\n", (cfg->tstart), (cfg->tend), (cfg->tstep) );
    fprintf(out, "%f %d %d %d\n", (cfg->steps.x), (cfg->dim.x), (cfg->crop0.x), (cfg->crop1.x));
    fprintf(out, "%f %d %d %d\n", (cfg->steps.y), (cfg->dim.y), (cfg->crop0.y), (cfg->crop1.y));
    fprintf(out, "%f %d %d %d\n", (cfg->steps.z), (cfg->dim.z), (cfg->crop0.z), (cfg->crop1.z));
    fprintf(out, "%d\n", (cfg->medianum));

    for (i = 0; i < cfg->medianum; i++) {
        fprintf(out, "%f %f %f %f\n", (cfg->prop[i].mus), (cfg->prop[i].g), (cfg->prop[i].mua), (cfg->prop[i].n));
    }

    fprintf(out, "%d", (cfg->detnum));

    for (i = 0; i < cfg->detnum; i++) {
        fprintf(out, "%f %f %f %f\n", (cfg->detpos[i].x), (cfg->detpos[i].y), (cfg->detpos[i].z), (cfg->detpos[i].w));
    }
}





/**
 * @brief Load media index data volume (.bin or .vol) to the memory
 *
 * @param[in] filename: file name to the binary volume data (support 1,2 and 4 bytes per voxel)
 * @param[in] cfg: simulation configuration
 */

void mcx_loadvolume(char* filename, Config* cfg, int isbuf) {
    unsigned int i, datalen, res;
    unsigned char* inputvol = NULL;
    FILE* fp;

    if (!isbuf) {
        if (strstr(filename, ".json") != NULL) {
            int status;
            Grid3D grid = {&(cfg->vol), &(cfg->dim), {1.f, 1.f, 1.f}, cfg->isrowmajor};

            if (cfg->issrcfrom0) {
                memset(&(grid.orig.x), 0, sizeof(float3));
            }

            status = mcx_load_jsonshapes(&grid, filename);

            if (status) {
                MCX_ERROR(status, mcx_last_shapeerror());
            }

            return;
        }

        if (mcx_loadjdatavolume(filename, cfg)) { /* a JNIfTI (.jnii, .bnii) or JData volume */
            return;
        }

        fp = fopen(filename, "rb");

        if (fp == NULL) {
            MCX_ERROR(-5, "the specified binary volume file does not exist");
        }
    }

    if (cfg->vol) {
        free(cfg->vol);
        cfg->vol = NULL;
    }

    /* the formats this reads; a -K given as a number was not checked here,
       and a width of 0 passed every size test below and was then memcpy'd
       as 4 bytes a voxel */
    if (!(cfg->mediabyte == 1 || cfg->mediabyte == 2 || cfg->mediabyte == 4
            || (cfg->mediabyte >= MEDIA_ASGN_F2H && cfg->mediabyte <= MEDIA_AS_SHORT))) {
        MCX_ERROR(-1, "Unsupported media format");
    }

    /* the product is 32-bit, as is every index into the volume after it; a
       Dim it does not fit in wraps around to a small allocation that the
       loops below then overrun */
    if (cfg->dim.x == 0 || cfg->dim.y == 0 || cfg->dim.z == 0 ||
            (uint64_t)cfg->dim.x * cfg->dim.y * cfg->dim.z > 0x7FFFFFFFu) {
        MCX_ERROR(-1, "Domain.Dim must be three positive numbers whose product is below 2^31");
    }

    datalen = cfg->dim.x * cfg->dim.y * cfg->dim.z;

    /* a volume handed over in memory -- a JData array from Shapes -- must hold
       as many bytes as the file read below would: Dim voxels of the media
       format's size */
    if (isbuf && (uint64_t)datalen * ((cfg->mediabyte == MEDIA_ASGN_F2H) ? 16 : ((cfg->mediabyte == MEDIA_AS_F2H || cfg->mediabyte == MEDIA_2LABEL_SPLIT) ? 8 : MIN(cfg->mediabyte, 4))) > mcx_jdata_bytes) {
        MCX_ERROR(-6, "the volume array in Shapes is smaller than Domain.Dim and Domain.MediaFormat require");
    }

    mcx_jdata_bytes = (size_t) -1; /* used up: a later buffer is a caller's own */

    cfg->vol = (unsigned int*)malloc(sizeof(unsigned int) * datalen * (1 + (cfg->mediabyte == MEDIA_2LABEL_SPLIT || cfg->mediabyte == MEDIA_ASGN_F2H)));

    if (!isbuf) {
        if (cfg->mediabyte == MEDIA_AS_F2H) {
            inputvol = (unsigned char*)malloc(sizeof(unsigned char) * (datalen << 3));
        } else if (cfg->mediabyte == MEDIA_ASGN_F2H) {
            inputvol = (unsigned char*)malloc(sizeof(unsigned char) * (datalen << 4));
        } else if (cfg->mediabyte >= 4) {
            inputvol = (unsigned char*)(cfg->vol);
        } else {
            inputvol = (unsigned char*)malloc(sizeof(unsigned char) * cfg->mediabyte * datalen);
        }

        res = fread(inputvol, sizeof(unsigned char) * ((cfg->mediabyte == MEDIA_ASGN_F2H) ? 16 : ((cfg->mediabyte == MEDIA_AS_F2H || cfg->mediabyte == MEDIA_2LABEL_SPLIT) ? 8 : MIN(cfg->mediabyte, 4))), datalen, fp);
        fclose(fp);

        if (res != datalen) {
            MCX_ERROR(-6, "file size does not match specified dimensions");
        }
    } else {
        inputvol = (unsigned char*)filename;
    }

    if (cfg->mediabyte == 1) { /*convert all format into 4-byte int index*/
        unsigned char* val = inputvol;

        for (i = 0; i < datalen; i++) {
            cfg->vol[i] = val[i];
        }
    } else if (cfg->mediabyte == 2) {
        unsigned short* val = (unsigned short*)inputvol;

        for (i = 0; i < datalen; i++) {
            cfg->vol[i] = val[i];
        }
    } else if (cfg->mediabyte == 4) {
        memcpy(cfg->vol, inputvol, (datalen << 2));
    } else if (cfg->mediabyte == MEDIA_MUA_FLOAT) {
        union {
            float f;
            uint  i;
        } f2i;
        float* val = (float*)inputvol;

        for (i = 0; i < datalen; i++) {
            f2i.f = val[i] * cfg->unitinmm;

            if (f2i.i == 0) { /*avoid being detected as a 0-label voxel*/
                f2i.f = EPS;
            }

            if (val[i] != val[i] || f2i.i == SIGN_BIT) { /*if input is nan in continuous medium, convert to 0-voxel*/
                f2i.i = 0;
            }

            cfg->vol[i] = f2i.i;
        }
    } else if (cfg->mediabyte == MEDIA_AS_F2H || cfg->mediabyte == MEDIA_ASGN_F2H) {
        float* val = (float*)inputvol;
        float f2h[2];
        int offset = (cfg->mediabyte == MEDIA_ASGN_F2H);

        for (i = 0; i < datalen; i++) {
            f2h[0] = val[i << (1 + offset)] * cfg->unitinmm;       // mua
            f2h[1] = val[(i << (1 + offset)) + 1] * cfg->unitinmm; // mus
            cfg->vol[i] = mcx_float2half2(f2h);

            if (f2h[0] != f2h[0] || f2h[1] != f2h[1]) { /*if one of mua/mus is nan in continuous medium, convert to 0-voxel*/
                cfg->vol[i] = 0;

                if (cfg->mediabyte == MEDIA_AS_F2H) {
                    continue;
                }
            }

            if (cfg->mediabyte == MEDIA_ASGN_F2H) {
                f2h[0] = val[(i << 2) + 2];   // g
                f2h[1] = val[(i << 2) + 3];   // n
                cfg->vol[i + datalen] = mcx_float2half2(f2h);
            }
        }
    } else if (cfg->mediabyte == MEDIA_2LABEL_SPLIT) {
        memcpy(cfg->vol, inputvol, (datalen << 3));
    } else if (isbuf) { /* other 4-byte packed formats, such as labelplus; a file is read into cfg->vol directly */
        memcpy(cfg->vol, inputvol, (datalen << 2));
    }

    int medianum = MAX(cfg->medianum, cfg->polmedianum + 1);

    if (cfg->mediabyte <= 4)
        for (i = 0; i < datalen; i++) {
            if (cfg->vol[i] >= medianum) {
                MCX_ERROR(-6, "medium index exceeds the specified medium types");
            }
        }

    if (!isbuf && (cfg->mediabyte < 4 || cfg->mediabyte == MEDIA_AS_F2H || cfg->mediabyte == MEDIA_ASGN_F2H)) {
        free(inputvol);
    }
}

#endif

/**
 * @brief Initialize the replay data structure from detected photon data - in embedded mode (MATLAB/Python)
 *
 * @param[in,out] cfg: simulation configuration
 * @param[in] detps: detected photon data
 * @param[in] dimdetps: the dimension vector of the detected photon data
 * @param[in] seedbyte: the number of bytes per RNG seed
 */

void mcx_replayinit(Config* cfg, float* detps, int dimdetps[2], int seedbyte) {
    int i, j, hasdetid = 0, offset;
    float plen;

    if (cfg->seed == SEED_FROM_FILE && detps == NULL) {
        MCX_ERROR(-6, "you give cfg.seed for replay, but did not specify cfg.detphotons.\nPlease define it as the detphoton output from the baseline simulation\n");
    }

    if (detps == NULL || cfg->seed != SEED_FROM_FILE) {
        return;
    }

    if (cfg->nphoton != dimdetps[1]) {
        MCX_ERROR(-6, "the column numbers of detphotons and seed do not match\n");
    }

    if (seedbyte == 0) {
        MCX_ERROR(-6, "the seed input is empty");
    }

    hasdetid = SAVE_DETID(cfg->savedetflag);
    offset = SAVE_NSCAT(cfg->savedetflag) * (cfg->medianum - 1);

    if (((!hasdetid) && cfg->detnum > 1) || !SAVE_PPATH(cfg->savedetflag)) {
        MCX_ERROR(-6, "please rerun the baseline simulation and save detector ID (D) and partial-path (P) using cfg.savedetflag='dp' ");
    }

    cfg->replay.weight = (float*) malloc(cfg->nphoton * sizeof(float));
    cfg->replay.tof = (float*) calloc(cfg->nphoton, sizeof(float));
    cfg->replay.detid = (int*) calloc(cfg->nphoton, sizeof(int));

    cfg->nphoton = 0;

    for (i = 0; i < dimdetps[1]; i++) {
        if (cfg->replaydet <= 0 || cfg->replaydet == ((int) (detps[i * dimdetps[0]]) & 0xFFFF)) {
            if (cfg->srcid <= 0 || (((int) (detps[i * dimdetps[0]]) & 0xFFFF0000) && cfg->srcid == (((int) (detps[i * dimdetps[0]]) & 0xFFFF0000) >> 16))) {
                if (i != cfg->nphoton) {
                    memcpy((char*) (cfg->replay.seed) + cfg->nphoton * seedbyte,
                           (char*) (cfg->replay.seed) + i * seedbyte,
                           seedbyte);
                }

                cfg->replay.weight[cfg->nphoton] = 1.f;
                cfg->replay.tof[cfg->nphoton] = 0.f;
                cfg->replay.detid[cfg->nphoton] = (hasdetid) ? (int) (detps[i * dimdetps[0]]) : 1;

                for (j = hasdetid; j < cfg->medianum - 1 + hasdetid; j++) {
                    plen = detps[i * dimdetps[0] + offset + j];
                    cfg->replay.weight[cfg->nphoton] *= expf(-cfg->prop[j - hasdetid + 1].mua * plen);
                    plen *= cfg->unitinmm;
                    cfg->replay.tof[cfg->nphoton] += plen * R_C0 * cfg->prop[j - hasdetid + 1].n;
                }

                if (cfg->replay.tof[cfg->nphoton] < cfg->tstart
                        || cfg->replay.tof[cfg->nphoton] > cfg->tend) { /*need to consider -g*/
                    continue;
                }

                cfg->nphoton++;
            }
        }
    }

    cfg->replay.weight = (float*) realloc(cfg->replay.weight, cfg->nphoton * sizeof(float));
    cfg->replay.tof = (float*) realloc(cfg->replay.tof, cfg->nphoton * sizeof(float));
    cfg->replay.detid = (int*) realloc(cfg->replay.detid, cfg->nphoton * sizeof(int));
}

/**
 * @brief Initialize the replay data structure from detected photon data - in standalone mode
 *
 * @param[in,out] cfg: simulation configuration
 * @param[in] detps: detected photon data
 * @param[in] dimdetps: the dimension vector of the detected photon data
 * @param[in] seedbyte: the number of bytes per RNG seed
 */

void mcx_replayprep(int* detid, float* ppath, History* his, Config* cfg) {
    int i, j;
    float plen;
    cfg->nphoton = 0;

    for (i = 0; i < his->savedphoton; i++) {
        if (cfg->replaydet <= 0 || (detid && cfg->replaydet == (detid[i] & 0xFFFF))) {
            if (i != cfg->nphoton) {
                memcpy((char*)(cfg->replay.seed) + cfg->nphoton * his->seedbyte, (char*)(cfg->replay.seed) + i * his->seedbyte, his->seedbyte);
            }

            cfg->replay.weight[cfg->nphoton] = 1.f;
            cfg->replay.tof[cfg->nphoton] = 0.f;
            cfg->replay.detid[cfg->nphoton] = (detid != NULL) ? detid[i] : 1;

            for (j = 0; j < his->maxmedia; j++) {
                plen = ppath[i * his->maxmedia + j] * his->unitinmm;
                cfg->replay.weight[cfg->nphoton] *= expf(-cfg->prop[j + 1].mua * plen);
                cfg->replay.tof[cfg->nphoton] += plen * R_C0 * cfg->prop[j + 1].n;
            }

            if (cfg->replay.tof[cfg->nphoton] < cfg->tstart || cfg->replay.tof[cfg->nphoton] > cfg->tend) { /*need to consider -g*/
                continue;
            }

            cfg->nphoton++;
        }
    }

    cfg->replay.seed = realloc(cfg->replay.seed, cfg->nphoton * his->seedbyte);
    cfg->replay.weight = (float*)realloc(cfg->replay.weight, cfg->nphoton * sizeof(float));
    cfg->replay.tof = (float*)realloc(cfg->replay.tof, cfg->nphoton * sizeof(float));
    cfg->replay.detid = (int*)realloc(cfg->replay.detid, cfg->nphoton * sizeof(int));
    cfg->minenergy = 0.f;
}

/**
 * @brief Return the number of adjoint Jacobian channels
 *
 * the rows of cfg.sdmap/Optode.SDMap if given, otherwise every source/detector pair (Ns*Nd);
 * only valid after the detectors are appended as adjoint sources
 * @param[in] cfg: simulation configuration
 */

unsigned int mcx_jacchannels(Config* cfg) {
    return (cfg->sdmap) ? cfg->sdmaplen : (cfg->extrasrclen + 1 - cfg->detnum) * cfg->detnum;
}

/**
 * @brief Return the 0-based (source, detector) pair of each adjoint Jacobian channel
 *
 * a copy of cfg.sdmap if given, otherwise all pairs with the detector index varying the fastest;
 * the caller frees the returned buffer of 2*mcx_jacchannels(cfg) values
 * @param[in] cfg: simulation configuration
 */

unsigned int* mcx_getsdmap(Config* cfg) {
    unsigned int nch = mcx_jacchannels(cfg), Nd = cfg->detnum;
    unsigned int* sdmap = (unsigned int*)malloc(sizeof(unsigned int) * 2 * (nch > 0 ? nch : 1));

    for (unsigned int i = 0; i < nch; i++) {
        sdmap[i << 1]       = (cfg->sdmap) ? cfg->sdmap[i << 1] : i / Nd;
        sdmap[(i << 1) + 1] = (cfg->sdmap) ? cfg->sdmap[(i << 1) + 1] : i % Nd;
    }

    return sdmap;
}

/**
 * @brief Return the 1-based source slots that the Jacobian channels of cfg.sdmap use
 *
 * In the adjoint mode, every source and every detector is a source slot (srcid=-1), and each
 * photon is launched from a slot drawn at random; with cfg.sdmap, only the slots of the sources
 * and detectors of its channels are needed. Returns NULL and sets *nslot to 0 when all slots are
 * needed or this does not apply; otherwise the caller frees the *nslot slots returned, in order.
 * @param[in] cfg: simulation configuration
 * @param[out] nslot: the number of slots returned
 */

unsigned int* mcx_getsrcslots(Config* cfg, unsigned int* nslot) {
    unsigned int nall = cfg->extrasrclen + 1, Ns, i;
    unsigned int* slots;
    unsigned char* used;

    *nslot = 0;

    if (!cfg->sdmap || !MCX_IS_ADJOINT_TYPE(cfg->outputtype) || cfg->srcid >= 0 || cfg->seed == SEED_FROM_FILE ||
            cfg->detnum == 0 || cfg->extrasrclen < cfg->detnum) {
        return NULL;
    }

    Ns = nall - cfg->detnum;
    used = (unsigned char*)calloc(nall, 1);

    for (i = 0; i < cfg->sdmaplen; i++) {
        if (cfg->sdmap[i << 1] < Ns && cfg->sdmap[(i << 1) + 1] < cfg->detnum) {
            used[cfg->sdmap[i << 1]] = 1;
            used[Ns + cfg->sdmap[(i << 1) + 1]] = 1;
        }
    }

    slots = (unsigned int*)malloc(sizeof(unsigned int) * nall);

    for (i = 0; i < nall; i++) {
        if (used[i]) {
            slots[(*nslot)++] = i + 1;
        }
    }

    free(used);

    if (*nslot == nall || *nslot == 0) {
        free(slots);
        *nslot = 0;
        return NULL;
    }

    return slots;
}

/**
 * @brief Return the number of solutions (source slots) the output field stores
 *
 * 1, unless several sources are stored separately (srcid=-1, as the adjoint mode does); then
 * one per source slot, or with cfg.sdmap, only those of the slots its channels use, in the
 * order of mcx_getsrcslots()
 * @param[in] cfg: simulation configuration
 */

unsigned int mcx_fieldslots(Config* cfg) {
    unsigned int nslot;

    if (!(cfg->extrasrclen && cfg->srcid < 0)) {
        return 1;
    }

    free(mcx_getsrcslots(cfg, &nslot));
    return nslot ? nslot : cfg->extrasrclen + 1;
}

/**
 * @brief Validate all input fields, and warn incompatible inputs
 *
 * Perform self-checking and raise exceptions or warnings when input error is detected
 *
 * @param[in,out] cfg: simulation configuration
 * @param[in] detps: detected photon data
 * @param[in] dimdetps: the dimension vector of the detected photon data
 * @param[in] seedbyte: the number of bytes per RNG seed
 */

void mcx_validatecfg(Config* cfg, float* detps, int dimdetps[2], int seedbyte) {
    int i, gates;
    unsigned int partialdata =
        (cfg->medianum - 1) * (SAVE_NSCAT(cfg->savedetflag) + SAVE_PPATH(cfg->savedetflag) + SAVE_MOM(cfg->savedetflag));
    unsigned int hostdetreclen =
        partialdata + SAVE_DETID(cfg->savedetflag) + 3 * (SAVE_PEXIT(cfg->savedetflag) + SAVE_VEXIT(cfg->savedetflag))
        + SAVE_W0(cfg->savedetflag);
    hostdetreclen += cfg->polmedianum ? (4 * SAVE_IQUV(cfg->savedetflag)) : 0; // for polarized photon simulation

    if (!(cfg->mediabyte == 1 || cfg->mediabyte == 2 || cfg->mediabyte == 4
            || (cfg->mediabyte >= MEDIA_ASGN_F2H && cfg->mediabyte <= MEDIA_AS_SHORT))) {
        MCX_ERROR(-1, "Unsupported media format");
    }

    /* the source count sizes the normalization and output arrays; nought or a
       negative count (an int read into unsigned arithmetic) allocated nothing,
       or a wrapped-around size, and both were written past */
    if (cfg->srcnum < 1 || cfg->srcnum > 1000000) {
        MCX_ERROR(-1, "Optode.Source.SrcNum (the number of patterns) must be between 1 and 1000000");
    }

    if (!cfg->issave2pt && cfg->issaveref) {
        cfg->issaveref = 0;
    }

    if (!cfg->issrcfrom0) {
        cfg->srcpos.x--;
        cfg->srcpos.y--;
        cfg->srcpos.z--; /*convert to C index, grid center*/

        if (cfg->extrasrclen) {
            for (int i = 0; i < cfg->extrasrclen; i++) {
                cfg->srcdata[i].srcpos.x--;
                cfg->srcdata[i].srcpos.y--;
                cfg->srcdata[i].srcpos.z--;
            }
        }
    }

    if (cfg->tstep == 0.f || cfg->tstep >= VERY_BIG) {
        cfg->tstep = cfg->tend;  /* tstep not given (pmcx/mcxlab): one time gate */
    }

    if (cfg->tstart >= cfg->tend || cfg->tstep == 0.f) {
        MCX_ERROR(-6, "incorrect time gate settings");
    }

    if (ABS(cfg->srcdir.x * cfg->srcdir.x + cfg->srcdir.y * cfg->srcdir.y + cfg->srcdir.z * cfg->srcdir.z - 1.f) > 1e-5) {
        MCX_ERROR(-6, "field 'srcdir' must be a unitary vector");
    }

    if (cfg->steps.x == 0.f || cfg->steps.y == 0.f || cfg->steps.z == 0.f) {
        MCX_ERROR(-6, "field 'steps' can not have zero elements");
    }

    gates = (int) ((cfg->tend - cfg->tstart) / cfg->tstep + 0.5);

    if (cfg->maxgate > gates) {
        cfg->maxgate = gates;
    }

    if (cfg->sradius > 0.f) {
        cfg->crop0.x = MAX((int) (cfg->srcpos.x - cfg->sradius), 0);
        cfg->crop0.y = MAX((int) (cfg->srcpos.y - cfg->sradius), 0);
        cfg->crop0.z = MAX((int) (cfg->srcpos.z - cfg->sradius), 0);
        cfg->crop1.x = MIN((int) (cfg->srcpos.x + cfg->sradius), cfg->dim.x - 1);
        cfg->crop1.y = MIN((int) (cfg->srcpos.y + cfg->sradius), cfg->dim.y - 1);
        cfg->crop1.z = MIN((int) (cfg->srcpos.z + cfg->sradius), cfg->dim.z - 1);
    } else if (cfg->sradius == 0.f) {
        memset(&(cfg->crop0), 0, sizeof(uint3));
        memset(&(cfg->crop1), 0, sizeof(uint3));
    } else {
        /*
            if -R is followed by a negative radius, mcx uses crop0/crop1 to set the cachebox
        */
        if (!cfg->issrcfrom0) {
            cfg->crop0.x--;
            cfg->crop0.y--;
            cfg->crop0.z--;  /*convert to C index*/
            cfg->crop1.x--;
            cfg->crop1.y--;
            cfg->crop1.z--;
        }
    }

    if (cfg->seed < 0 && cfg->seed != SEED_FROM_FILE) {
        cfg->seed = time(NULL);
    }

    for (i = 0; i < cfg->detnum; i++) {
        if (!cfg->issrcfrom0) {
            cfg->detpos[i].x--;
            cfg->detpos[i].y--;
            cfg->detpos[i].z--;  /*convert to C index*/
        }
    }

    if (cfg->shapedata && strstr(cfg->shapedata, ":") != NULL) {
        if (cfg->mediabyte > 4) {
            MCX_ERROR(-6, "rasterization of shapes must be used with label-based mediatype");
        }

        Grid3D grid = {&(cfg->vol), &(cfg->dim), {1.f, 1.f, 1.f}, 0};

        if (cfg->issrcfrom0) {
            memset(&(grid.orig.x), 0, sizeof(float3));
        }

        int status = mcx_parse_shapestring(&grid, cfg->shapedata);

        if (status) {
            MCX_ERROR(-6, mcx_last_shapeerror());
        }
    }

    mcx_preprocess(cfg);

    cfg->his.maxmedia = cfg->medianum - 1; /*skip medium 0*/
    cfg->his.detnum = cfg->detnum;
    cfg->his.srcnum = cfg->srcnum;
    cfg->his.colcount = hostdetreclen; /*column count=maxmedia+2*/
    cfg->his.savedetflag = cfg->savedetflag;
    mcx_replayinit(cfg, detps, dimdetps, seedbyte);
}

#ifndef MCX_CONTAINER



/**
 * @brief Load previously saved photon seeds from an .mch file for replay
 *
 * @param[in,out] cfg: simulation configuration
 */

void mcx_loadseedfile(Config* cfg) {
    History his;
    FILE* fp = fopen(cfg->seedfile, "rb");

    if (fp == NULL) {
        MCX_ERROR(-7, "can not open the specified history file");
    }

    if (fread(&his, sizeof(History), 1, fp) != 1) {
        MCX_ERROR(-7, "error when reading the history file");
    }

    if (his.savedphoton == 0 || his.seedbyte == 0) {
        MCX_ERROR(-7, "history file does not contain seed data, please re-run your simulation with '-q 1'");
    }

    if (his.maxmedia != cfg->medianum - 1) {
        MCX_ERROR(-7, "the history file was generated with a different media setting");
    }

    if (fseek(fp, his.savedphoton * his.colcount * sizeof(float), SEEK_CUR)) {
        MCX_ERROR(-7, "illegal history file");
    }

    cfg->replay.seed = malloc(his.savedphoton * his.seedbyte);

    if (cfg->replay.seed == NULL) {
        MCX_ERROR(-7, "can not allocate memory");
    }

    if (fread(cfg->replay.seed, his.seedbyte, his.savedphoton, fp) != his.savedphoton) {
        MCX_ERROR(-7, "error when reading the seed data");
    }

    cfg->seed = SEED_FROM_FILE;
    cfg->nphoton = his.savedphoton;

    if (cfg->outputtype == otJacobian || cfg->outputtype == otWP || cfg->outputtype == otDCS  || cfg->outputtype == otRF || cfg->outputtype == otRFmus || cfg->outputtype == otWLTOF || cfg->outputtype == otWPTOF) { //cfg->replaydet>0
        int i, j, hasdetid = 0, offset;
        float plen, *ppath;
        hasdetid = SAVE_DETID(his.savedetflag);
        offset = SAVE_NSCAT(his.savedetflag) * his.maxmedia;

        if (((!hasdetid) && cfg->detnum > 1) || !SAVE_PPATH(his.savedetflag)) {
            MCX_ERROR(-7, "please rerun the baseline simulation and save detector ID (D) and partial-path (P) using '-w DP'");
        }

        ppath = (float*)malloc(his.savedphoton * his.colcount * sizeof(float));
        cfg->replay.weight = (float*)malloc(his.savedphoton * sizeof(float));
        cfg->replay.tof = (float*)calloc(his.savedphoton, sizeof(float));
        cfg->replay.detid = (int*)calloc(his.savedphoton, sizeof(int));
        fseek(fp, sizeof(his), SEEK_SET);

        if (fread(ppath, his.colcount * sizeof(float), his.savedphoton, fp) != his.savedphoton) {
            MCX_ERROR(-7, "error when reading the seed data");
        }

        cfg->nphoton = 0;

        for (i = 0; i < his.savedphoton; i++)
            if (cfg->replaydet <= 0 || cfg->replaydet == (int)(ppath[i * his.colcount])) {
                if (i != cfg->nphoton) {
                    memcpy((char*)(cfg->replay.seed) + cfg->nphoton * his.seedbyte, (char*)(cfg->replay.seed) + i * his.seedbyte, his.seedbyte);
                }

                cfg->replay.weight[cfg->nphoton] = 1.f;
                cfg->replay.tof[cfg->nphoton] = 0.f;
                cfg->replay.detid[cfg->nphoton] = (hasdetid) ? (int)(ppath[i * his.colcount]) : 1;

                for (j = hasdetid; j < his.maxmedia + hasdetid; j++) {
                    plen = ppath[i * his.colcount + offset + j] * his.unitinmm;
                    cfg->replay.weight[cfg->nphoton] *= expf(-cfg->prop[j - hasdetid + 1].mua * plen);
                    cfg->replay.tof[cfg->nphoton] += plen * R_C0 * cfg->prop[j - hasdetid + 1].n;
                }

                if (cfg->replay.tof[cfg->nphoton] < cfg->tstart || cfg->replay.tof[cfg->nphoton] > cfg->tend) { /*need to consider -g*/
                    continue;
                }

                cfg->nphoton++;
            }

        free(ppath);
        cfg->replay.seed = realloc(cfg->replay.seed, cfg->nphoton * his.seedbyte);
        cfg->replay.weight = (float*)realloc(cfg->replay.weight, cfg->nphoton * sizeof(float));
        cfg->replay.tof = (float*)realloc(cfg->replay.tof, cfg->nphoton * sizeof(float));
        cfg->replay.detid = (int*)realloc(cfg->replay.detid, cfg->nphoton * sizeof(int));
        cfg->minenergy = 0.f;
    }

    fclose(fp);
}

#endif

/**
 * @brief Convert a row-major (C/C++) array to a column-major (MATLAB/FORTRAN) array
 *
 * @param[in,out] vol: a 3D array (wrapped in 1D) to be converted
 * @param[in] dim: the dimensions of the 3D array
 */

void  mcx_convertrow2col(unsigned int* vol, uint3* dim) {
    uint x, y, z;
    unsigned int dimxy, dimyz;
    unsigned int* newvol = NULL;

    if (vol == NULL || dim->x == 0 || dim->y == 0 || dim->z == 0) {
        return;
    }

    newvol = (unsigned int*)malloc(sizeof(unsigned int) * dim->x * dim->y * dim->z);
    dimxy = dim->x * dim->y;
    dimyz = dim->y * dim->z;

    for (x = 0; x < dim->x; x++)
        for (y = 0; y < dim->y; y++)
            for (z = 0; z < dim->z; z++) {
                newvol[z * dimxy + y * dim->x + x] = vol[x * dimyz + y * dim->z + z];
            }

    memcpy(vol, newvol, sizeof(unsigned int) * dim->x * dim->y * dim->z);
    free(newvol);
}

/**
 * @brief Convert a row-major (C/C++) array to a column-major (MATLAB/FORTRAN) array
 *
 * @param[in,out] vol: a 3D array (wrapped in 1D) to be converted
 * @param[in] dim: the dimensions of the 3D array
 */

void  mcx_convertrow2col64(size_t* vol, uint3* dim) {
    uint x, y, z;
    size_t dimxy, dimyz;
    size_t* newvol = NULL;

    if (vol == NULL || dim->x == 0 || dim->y == 0 || dim->z == 0) {
        return;
    }

    newvol = (size_t*)malloc(sizeof(size_t) * dim->x * dim->y * dim->z);
    dimxy = dim->x * dim->y;
    dimyz = dim->y * dim->z;

    for (x = 0; x < dim->x; x++)
        for (y = 0; y < dim->y; y++)
            for (z = 0; z < dim->z; z++) {
                newvol[z * dimxy + y * dim->x + x] = (vol)[x * dimyz + y * dim->z + z];
            }

    memcpy(vol, newvol, sizeof(size_t) * dim->x * dim->y * dim->z);
    free(newvol);
}

/**
 * @brief Convert a column-major (MATLAB/FORTRAN) array to a row-major (C/C++) array
 *
 * @param[in,out] vol: a 3D array (wrapped in 1D) to be converted
 * @param[in] dim: the dimensions of the 3D array
 */

void  mcx_convertcol2row(unsigned int** vol, uint3* dim) {
    uint x, y, z;
    unsigned int dimxy, dimyz;
    unsigned int* newvol = NULL;

    if (*vol == NULL || dim->x == 0 || dim->y == 0 || dim->z == 0) {
        return;
    }

    newvol = (unsigned int*)malloc(sizeof(unsigned int) * dim->x * dim->y * dim->z);
    dimxy = dim->x * dim->y;
    dimyz = dim->y * dim->z;

    for (z = 0; z < dim->z; z++)
        for (y = 0; y < dim->y; y++)
            for (x = 0; x < dim->x; x++) {
                newvol[x * dimyz + y * dim->z + z] = (*vol)[z * dimxy + y * dim->x + x];
            }

    memcpy(*vol, newvol, sizeof(unsigned int) * dim->x * dim->y * dim->z);
    free(newvol);
}

/**
 * @brief Convert a column-major (MATLAB/FORTRAN) array to a row-major (C/C++) array
 *
 * @param[in,out] vol: a 3D array (wrapped in 1D) to be converted
 * @param[in] dim: the dimensions of the 3D array
 */

void  mcx_convertcol2row4d(unsigned int** vol, uint4* dim) {
    uint x, y, z, w;
    unsigned int dimxyz, dimyzw, dimxy, dimzw;
    unsigned int* newvol = NULL;

    if (*vol == NULL || dim->x == 0 || dim->y == 0 || dim->z == 0 || dim->w == 0) {
        return;
    }

    newvol = (unsigned int*)malloc(sizeof(unsigned int) * dim->x * dim->y * dim->z * dim->w);
    dimxyz = dim->x * dim->y * dim->z;
    dimyzw = dim->y * dim->z * dim->w;
    dimxy = dim->x * dim->y;
    dimzw = dim->z * dim->w;

    for (w = 0; w < dim->w; w++)
        for (z = 0; z < dim->z; z++)
            for (y = 0; y < dim->y; y++)
                for (x = 0; x < dim->x; x++) {
                    newvol[x * dimyzw + y * dimzw + z * dim->w + w] = (*vol)[w * dimxyz + z * dimxy + y * dim->x + x];
                }

    free(*vol);
    *vol = newvol;
}

/**
 * @brief Check if a voxel contains background medium(0)
 *
 * This function check if a voxel contains background medium,
 * under SVMC mode
 *
 * @param[in] vol: high 32 bit of the input volume under SVMC mdoe
 */

int mcx_svmc_bgvoxel(int vol) {
    unsigned int lower;
    lower = (unsigned int)(vol & LOWER_MASK) >> 24;
    return !lower;
}

/**
 * @brief Pre-label the voxel near a detector for easy photon detection
 *
 * This function preprocess the volume and detector data and add the detector ID to the
 * upper 16bits of the voxel that the detector encompasses. If two detectors cover the same
 * voxel, the later one will overwrite the ID of the 1st one. In MCX kernel, the detector
 * coverage is tested for all detectors despite the label written (only used as a binary mask)
 *
 * @param[in] cfg: simulation configuration
 */

void  mcx_maskdet(Config* cfg) {
    uint d, dx, dy, dz, idx1d, zi, yi, c, count, isonecube;
    float x, y, z, ix, iy, iz, rx, ry, rz, d2, mind2, d2max, radius;
    unsigned int* padvol;
    const float corners[8][3] = {{0.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, {0.f, 1.f, 0.f}, {0.f, 0.f, 1.f},
        {1.f, 1.f, 0.f}, {1.f, 0.f, 1.f}, {0.f, 1.f, 1.f}, {1.f, 1.f, 1.f}
    };

    dx = cfg->dim.x + 2;
    dy = cfg->dim.y + 2;
    dz = cfg->dim.z + 2;

    isonecube = (cfg->dim.x == 1) && (cfg->dim.y == 1) && (cfg->dim.z == 1);

    /*handling boundaries in a volume search is tedious, I first pad vol by a layer of zeros,
      then I don't need to worry about boundaries any more*/

    padvol = (unsigned int*)calloc(dx * dy * sizeof(unsigned int), dz);

    for (zi = 1; zi <= cfg->dim.z; zi++)
        for (yi = 1; yi <= cfg->dim.y; yi++) {
            memcpy(padvol + zi * dy * dx + yi * dx + 1, cfg->vol + (zi - 1)*cfg->dim.y * cfg->dim.x + (yi - 1)*cfg->dim.x, cfg->dim.x * sizeof(int));
        }

    /**
     * The goal here is to find a set of voxels for each
     * detector so that the intersection between a sphere
     * of R=cfg->detradius,c0=cfg->detpos[d] and the object
     * surface (or bounding box) is fully covered.
     */
    for (d = 0; d < cfg->detnum; d++) {                     /*loop over each detector*/
        float zlo, zhi, ylo, yhi, xlo, xhi, maxdim;

        count = 0;
        radius = ABS(cfg->detpos[d].w);
        d2max = (radius + 1.7321f) * (radius + 1.7321f);

        if (!isfinite(radius) || !isfinite(cfg->detpos[d].x) || !isfinite(cfg->detpos[d].y) || !isfinite(cfg->detpos[d].z)) {
            MCX_ERROR(-1, "a detector position or radius is not a finite number");
        }

        /* search in a cube with edge length 2*R+3, in steps of half a voxel.  A
           detector far larger than the volume only reaches the volume, and its
           cube is searched only there: stepped through the whole of it, a
           radius of 1e12 never ends -- adding 0.5 to a float that large leaves
           it unchanged.  Every other detector keeps exactly the original walk. */
        zlo = ylo = xlo = -radius - 1.f;
        zhi = yhi = xhi = radius + 1.f;
        maxdim = MAX(MAX(cfg->dim.x, cfg->dim.y), cfg->dim.z);

        if (radius > 4.f * maxdim + 4.f) {
            zlo = -cfg->detpos[d].z;
            zhi = zlo + cfg->dim.z;
            ylo = -cfg->detpos[d].y;
            yhi = ylo + cfg->dim.y;
            xlo = -cfg->detpos[d].x;
            xhi = xlo + cfg->dim.x;

            if (fabsf(cfg->detpos[d].x) + fabsf(cfg->detpos[d].y) + fabsf(cfg->detpos[d].z) > 1e6f) {
                MCX_ERROR(-1, "a detector is placed too far from the volume");
            }
        }

        for (z = zlo; z <= zhi; z += 0.5f) {
            iz = z + cfg->detpos[d].z;

            for (y = ylo; y <= yhi; y += 0.5f) {
                iy = y + cfg->detpos[d].y;

                for (x = xlo; x <= xhi; x += 0.5f) {
                    ix = x + cfg->detpos[d].x;

                    if (iz < 0 || ix < 0 || iy < 0 || ix >= cfg->dim.x || iy >= cfg->dim.y || iz >= cfg->dim.z ||
                            x * x + y * y + z * z > (radius + 1.f) * (radius + 1.f)) {
                        continue;
                    }

                    mind2 = VERY_BIG;

                    for (c = 0; c < 8; c++) { /*test each corner of a voxel*/
                        rx = (int)ix - cfg->detpos[d].x + corners[c][0];
                        ry = (int)iy - cfg->detpos[d].y + corners[c][1];
                        rz = (int)iz - cfg->detpos[d].z + corners[c][2];
                        d2 = rx * rx + ry * ry + rz * rz;

                        if (d2 > d2max) { /*R+sqrt(3) to make sure the circle is fully corvered*/
                            mind2 = VERY_BIG;
                            break;
                        }

                        if (d2 < mind2) {
                            mind2 = d2;
                        }
                    }

                    if (mind2 == VERY_BIG || mind2 >= (radius + 0.5f * (1.f + isonecube)) * (radius + 0.5f * (1.f + isonecube))) {
                        continue;
                    }

                    idx1d = ((int)(iz + 1.f) * dy * dx + (int)(iy + 1.f) * dx + (int)(ix + 1.f)); /*1.f comes from the padded layer*/

                    if (cfg->mediabyte == MEDIA_2LABEL_SPLIT) {
                        unsigned int lower, upper;
                        lower = (unsigned int)(padvol[idx1d] & LOWER_MASK) >> 24;
                        upper = (unsigned int)(padvol[idx1d] & UPPER_MASK) >> 16;

                        if (lower || upper) { /*background voxel if both are 0, do nothing*/
                            if (!lower && upper) { /*a split voxel that contains background*/
                                cfg->vol[((int)iz * cfg->dim.y * cfg->dim.x + (int)iy * cfg->dim.x + (int)ix)] |= DET_MASK; /*set the highest bit to 1*/
                                count++;
                            } else if ((lower && !upper) || (lower && upper)) /*a split voxel that contains no background, check surrounding voxels*/
                                if (mcx_svmc_bgvoxel(padvol[idx1d + 1]) || mcx_svmc_bgvoxel(padvol[idx1d - 1]) || mcx_svmc_bgvoxel(padvol[idx1d + dx]) ||
                                        mcx_svmc_bgvoxel(padvol[idx1d - dx]) || mcx_svmc_bgvoxel(padvol[idx1d + dy * dx]) || mcx_svmc_bgvoxel(padvol[idx1d - dy * dx]) ||
                                        mcx_svmc_bgvoxel(padvol[idx1d + dx + 1]) || mcx_svmc_bgvoxel(padvol[idx1d + dx - 1]) || mcx_svmc_bgvoxel(padvol[idx1d - dx + 1]) ||
                                        mcx_svmc_bgvoxel(padvol[idx1d - dx - 1]) || mcx_svmc_bgvoxel(padvol[idx1d + dy * dx + 1]) || mcx_svmc_bgvoxel(padvol[idx1d + dy * dx - 1]) ||
                                        mcx_svmc_bgvoxel(padvol[idx1d - dy * dx + 1]) || mcx_svmc_bgvoxel(padvol[idx1d - dy * dx - 1]) || mcx_svmc_bgvoxel(padvol[idx1d + dy * dx + dx]) ||
                                        mcx_svmc_bgvoxel(padvol[idx1d + dy * dx - dx]) || mcx_svmc_bgvoxel(padvol[idx1d - dy * dx + dx]) || mcx_svmc_bgvoxel(padvol[idx1d - dy * dx - dx]) ||
                                        mcx_svmc_bgvoxel(padvol[idx1d + dy * dx + dx + 1]) || mcx_svmc_bgvoxel(padvol[idx1d + dy * dx + dx - 1]) || mcx_svmc_bgvoxel(padvol[idx1d + dy * dx - dx + 1]) ||
                                        mcx_svmc_bgvoxel(padvol[idx1d + dy * dx - dx - 1]) || mcx_svmc_bgvoxel(padvol[idx1d - dy * dx + dx + 1]) || mcx_svmc_bgvoxel(padvol[idx1d - dy * dx + dx - 1]) ||
                                        mcx_svmc_bgvoxel(padvol[idx1d - dy * dx - dx + 1]) || mcx_svmc_bgvoxel(padvol[idx1d - dy * dx - dx - 1])) {
                                    cfg->vol[((int)iz * cfg->dim.y * cfg->dim.x + (int)iy * cfg->dim.x + (int)ix)] |= DET_MASK; /*set the highest bit to 1*/
                                    count++;
                                }
                        }
                    } else {
                        if (padvol[idx1d]) /*looking for a voxel on the interface or bounding box*/
                            if (!(padvol[idx1d + 1] && padvol[idx1d - 1] && padvol[idx1d + dx] && padvol[idx1d - dx] && padvol[idx1d + dy * dx] && padvol[idx1d - dy * dx] &&
                                    padvol[idx1d + dx + 1] && padvol[idx1d + dx - 1] && padvol[idx1d - dx + 1] && padvol[idx1d - dx - 1] &&
                                    padvol[idx1d + dy * dx + 1] && padvol[idx1d + dy * dx - 1] && padvol[idx1d - dy * dx + 1] && padvol[idx1d - dy * dx - 1] &&
                                    padvol[idx1d + dy * dx + dx] && padvol[idx1d + dy * dx - dx] && padvol[idx1d - dy * dx + dx] && padvol[idx1d - dy * dx - dx] &&
                                    padvol[idx1d + dy * dx + dx + 1] && padvol[idx1d + dy * dx + dx - 1] && padvol[idx1d + dy * dx - dx + 1] && padvol[idx1d + dy * dx - dx - 1] &&
                                    padvol[idx1d - dy * dx + dx + 1] && padvol[idx1d - dy * dx + dx - 1] && padvol[idx1d - dy * dx - dx + 1] && padvol[idx1d - dy * dx - dx - 1])) {
                                cfg->vol[((int)iz * cfg->dim.y * cfg->dim.x + (int)iy * cfg->dim.x + (int)ix)] |= DET_MASK; /*set the highest bit to 1*/
                                count++;
                            }
                    }
                }
            }
        }

        if (cfg->issavedet && count == 0) {
            MCX_FPRINTF(stderr, S_RED "WARNING: detector %d is not located on an interface, please check coordinates.\n" S_RESET, d + 1);
        }
    }

    free(padvol);

#ifndef MCX_CONTAINER

    if (cfg->isdumpmask) {
        mcx_dumpmask(cfg);
    }

#endif
}

/**
 * @brief Save the pre-masked volume (with detector ID) to an nii file
 *
 * To test the results, you should use -M to dump the det-mask, load
 * it in matlab, and plot the interface containing the detector with
 * pcolor() (has the matching index), and then draw a circle with the
 * radius and center set in the input file. the pixels should completely
 * cover the circle.
 *
 * @param[in] cfg: simulation configuration
 */

#ifndef MCX_CONTAINER

void mcx_dumpmask(Config* cfg) {
    char fname[MAX_FULL_PATH];

    if (cfg->rootpath[0]) {
        sprintf(fname, "%s%c%s_vol", cfg->rootpath, pathsep, cfg->session);
    } else {
        sprintf(fname, "%s_vol", cfg->session);
    }

    if (cfg->outputformat == ofJNifti || cfg->outputformat == ofBJNifti) {
        uint dims[] = {cfg->dim.x, cfg->dim.y, cfg->dim.z};
        size_t datalen = sizeof(uint) * cfg->dim.x * cfg->dim.y * cfg->dim.z;
        float voxelsize[] = {cfg->steps.x, cfg->steps.y, cfg->steps.z};
        uint* buf = malloc(datalen);
        memcpy(buf, cfg->vol, datalen);
        mcx_convertcol2row((uint**)(&buf), (uint3*)dims);

        if (cfg->outputformat == ofJNifti) {
            mcx_savelabelvol(buf, dims, voxelsize, fname, 0, cfg);
        } else {
            mcx_savelabelvol(buf, dims, voxelsize, fname, 1, cfg);
        }

        free(buf);
    } else {
        mcx_savenii((float*)cfg->vol, cfg->dim.x * cfg->dim.y * cfg->dim.z, fname, NIFTI_TYPE_UINT32, ofNifti, cfg);
    }

    if (cfg->isdumpmask == 1 && cfg->isdumpjson == 0) { /*if dumpmask>1, simulation will also run*/
        MCX_FPRINTF(cfg->flog, "volume mask is saved in %s\n", fname);
        mcx_clearcfg(cfg);
        exit(0);
    }
}


#endif

/** 1 after -l none: the log goes to the null device, and the progress bar, drawn on the terminal, is dropped */
static int mcx_lognull = 0;

/** 1 if a -l argument names the null device: 'none' (any case), or 'NUL' or '/dev/null' on every OS */
static int mcx_isnulllog(const char* arg) {
    const char* names[] = {"none", "nul"};
    int i, j;

    if (arg == NULL) {
        return 0;
    }

    if (strcmp(arg, "/dev/null") == 0) {
        return 1;
    }

    for (i = 0; i < 2; i++) {
        for (j = 0; names[i][j] && tolower((unsigned char)arg[j]) == names[i][j]; j++);

        if (names[i][j] == '\0' && arg[j] == '\0') {
            return 1;
        }
    }

    return 0;
}

/**
 * @brief Print a progress bar
 *
 * When -D P is specified, this function prints and update a progress bar.
 *
 * @param[in] percent: the percentage value from 1 to 100
 * @param[in] cfg: simulation configuration
 */

void mcx_progressbar(float percent, Config* cfg) {
    if (mcx_lognull) {
        return;
    }

    unsigned int percentage, j, colwidth = 79;
    static unsigned int oldmarker = 0xFFFFFFFF;

#ifndef MCX_CONTAINER
#ifdef TIOCGWINSZ
    struct winsize ttys = {0, 0, 0, 0};
    ioctl(0, TIOCGWINSZ, &ttys);
    colwidth = ttys.ws_col;

    if (colwidth == 0) {
        colwidth = 79;
    }

#endif
#endif
    percent = MIN(percent, 1.f);

    percentage = percent * (colwidth - 18);

    if (percentage != oldmarker) {
        if (percent != -0.f)
            for (j = 0; j < colwidth; j++) {
                MCX_FPRINTF(stdout, "\b");
            }

        oldmarker = percentage;
        MCX_FPRINTF(stdout, S_YELLOW"Progress: [");

        for (j = 0; j < percentage; j++) {
            MCX_FPRINTF(stdout, "=");
        }

        MCX_FPRINTF(stdout, (percentage < colwidth - 18) ? ">" : "=");

        for (j = percentage; j < colwidth - 18; j++) {
            MCX_FPRINTF(stdout, " ");
        }

        MCX_FPRINTF(stdout, "] %3d%%" S_RESET, (int)(percent * 100));
#if defined(MCX_CONTAINER) && (defined(MATLAB_MEX_FILE) || defined(OCTAVE_API_VERSION_NUMBER))
        mcx_matlab_flush();
#else
        fflush(stdout);
#endif
    }
}

/**
 * @brief Function to read a single parameter value followed by a command line option
 *
 * This function reads different types of parameter values following a command line option.
 *
 * @param[in] argc: the number of total command line parameters
 * @param[in] argv: the pointer to all command line options
 * @param[in] id: which parameter to be parsed
 * @param[out] output: the pointer to which the parsed value to be written
 * @param[in] type: the type of data support char, int, float, string, bytenumlist, floatlist
 */

int mcx_readarg(int argc, char* argv[], int id, void* output, const char* type) {
    /*
        when a binary option is given without a following number (0~1),
        we assume it is 1
    */
    if (strcmp(type, "char") == 0 && (id >= argc - 1 || (argv[id + 1][0] < '0' || argv[id + 1][0] > '9'))) {
        *((char*)output) = 1;
        return id;
    }

    if (id < argc - 1) {
        if (strcmp(type, "char") == 0) {
            *((char*)output) = atoi(argv[id + 1]);
        } else if (strcmp(type, "int") == 0) {
            *((int*)output) = atoi(argv[id + 1]);
        } else if (strcmp(type, "float") == 0) {
            *((float*)output) = atof(argv[id + 1]);
        } else if (strcmp(type, "string") == 0) {
            strcpy((char*)output, argv[id + 1]);
        } else if (strcmp(type, "bytenumlist") == 0) {
            char* nexttok, *numlist = (char*)output;
            int len = 0, i;
            nexttok = strtok(argv[id + 1], " ,;");

            while (nexttok) {
                if (len >= MAX_DEVICE - 1) { /* room for the terminating zero */
                    break;
                }

                numlist[len++] = (char)(atoi(nexttok)); /*device id<256*/

                for (i = 0; i < len - 1; i++) /* remove duplicaetd ids */
                    if (numlist[i] == numlist[len - 1]) {
                        numlist[--len] = '\0';
                        break;
                    }

                nexttok = strtok(NULL, " ,;");
                /*if(len>=MAX_DEVICE) break;*/
            }
        } else if (strcmp(type, "floatlist") == 0) {
            char* nexttok;
            float* numlist = (float*)output;
            int len = 0;
            nexttok = strtok(argv[id + 1], " ,;");

            while (nexttok) {
                if (len >= MAX_DEVICE) { /* the lists read this way are MAX_DEVICE long */
                    break;
                }

                numlist[len++] = atof(nexttok); /*device id<256*/
                nexttok = strtok(NULL, " ,;");
            }
        }
    } else {
        MCX_ERROR(-1, "incomplete input");
    }

    return id + 1;
}

#ifndef MCX_CONTAINER
/**
 * @brief Reads the string value that follows a command line option into a
 * buffer of len bytes.
 *
 * mcx_readarg's "string" type has no size to go by and copies whatever it is
 * given -- a long -s overran the 64-byte session name into the fields after
 * it.  This one refuses a value that does not fit instead.
 */
static int mcx_readstrarg(int argc, char* argv[], int id, char* output, size_t len) {
    if (id >= argc - 1) {
        MCX_ERROR(-1, "incomplete input");
    }

    if (strlen(argv[id + 1]) >= len) {
        char msg[MAX_PATH_LENGTH];
        snprintf(msg, MAX_PATH_LENGTH, "the value given to %s is too long (at most %u characters)", argv[id], (unsigned int)(len - 1));
        MCX_ERROR(-1, msg);
    }

    strcpy(output, argv[id + 1]);
    return id + 1;
}
#endif

/**
 * @brief Test if a long command line option is supported
 *
 * This function returns 1 if a long option is found, and 0 otherwise
 *
 * @param[in] opt: the long command line option string
 */

int mcx_remap(char* opt) {
    int i = 0;

    while (shortopt[i] != '\0') {
        if (strcmp(opt, fullopt[i]) == 0) {
            opt[1] = shortopt[i];

            if (shortopt[i] != '-') {
                opt[2] = '\0';
            }

            return 0;
        }

        i++;
    }

    return 1;
}

#ifndef MCX_CONTAINER

/**
 * @brief Main function to read user command line options
 *
 * This function process user command line inputs and parse all short and long options.
 *
 * @param[in] argc: the number of total command line parameters
 * @param[in] argv: the pointer to all command line options
 * @param[in] cfg: simulation configuration
 */

void mcx_parsecmd(int argc, char* argv[], Config* cfg) {
    int i = 1, isinteractive = 1, len;
    char filename[MAX_PATH_LENGTH] = {0}, *jsoninput = NULL, issavelog = -1;
    char logfile[MAX_PATH_LENGTH] = {0};
    float np = 0.f;

#if defined(_WIN32) && defined(USE_OS_TIMER) && !defined(MCX_CONTAINER)
    EnableVTMode();
#endif

    if (argc <= 1) {
        mcx_usage(cfg, argv[0]);
        exit(0);
    }

    while (i < argc) {
        if (argv[i][0] == '-') {
            if (argv[i][1] == '-') {
                if (mcx_remap(argv[i])) {
                    MCX_FPRINTF(cfg->flog, "%s: %s", T_("Command option"), argv[i]);
                    MCX_ERROR(-2, T_("unknown verbose option"));
                }
            } else if (strlen(argv[i]) > 2) {
                MCX_FPRINTF(cfg->flog, "%s: %s", T_("Command option"), argv[i]);
                MCX_ERROR(-2, T_("unknown short option"));
            }

            if (argv[i][1] <= 'z' && argv[i][1] >= 'A') {
                flagset[(int)(argv[i][1])] = 1;
            }

            switch (argv[i][1]) {
                case 'h':
                    mcx_usage(cfg, argv[0]);
                    exit(0);

                case 'i':
                    if (filename[0]) {
                        MCX_ERROR(-2, T_("you can not specify both interactive mode and config file"));
                    }

                    isinteractive = 1;
                    break;

                case 'f':
                    isinteractive = 0;

                    if (i < argc - 1 && argv[i + 1][0] == '{') {
                        jsoninput = argv[i + 1];
                        i++;
                    } else if (i == argc - 1 || argv[i + 1][0] == '-') {
                        runcommand("", "", &jsoninput);
                        isinteractive = 2;
                        i += (i < argc - 1);
                    } else {
                        i = mcx_readstrarg(argc, argv, i, filename, sizeof(filename));
                    }

                    break;

                case 'n':
                    i = mcx_readarg(argc, argv, i, &(np), "float");
                    cfg->nphoton = (size_t)np;
                    break;

                case 't':
                    i = mcx_readarg(argc, argv, i, &(cfg->nthread), "int");
                    break;

                case 'T':
                    i = mcx_readarg(argc, argv, i, &(cfg->nblocksize), "int");
                    break;

                case 's':
                    i = mcx_readstrarg(argc, argv, i, cfg->session, sizeof(cfg->session));
                    break;

                case 'a':
                    i = mcx_readarg(argc, argv, i, &(cfg->isrowmajor), "char");
                    break;

                case 'q':
                    i = mcx_readarg(argc, argv, i, &(cfg->issaveseed), "char");
                    break;

                case 'g':
                    i = mcx_readarg(argc, argv, i, &(cfg->maxgate), "int");
                    break;

                case 'b':
                    i = mcx_readarg(argc, argv, i, &(cfg->isreflect), "char");
                    cfg->isref3 = cfg->isreflect;
                    break;

                case 'B':
                    if (i < argc + 1) {
                        strncpy(cfg->bc, argv[i + 1], 12);
                    }

                    i++;
                    break;

                case 'd':
                    i = mcx_readarg(argc, argv, i, &(cfg->issavedet), "char");
                    break;

                case 'm':
                    i = mcx_readarg(argc, argv, i, &(cfg->ismomentum), "char");

                    if (cfg->ismomentum) {
                        cfg->issavedet = 1;
                    }

                    break;

                case 'r':
                    i = mcx_readarg(argc, argv, i, &(cfg->respin), "int");
                    break;

                case 'S':
                    i = mcx_readarg(argc, argv, i, &(cfg->issave2pt), "char");
                    break;

                case 'p':
                    i = mcx_readarg(argc, argv, i, &(cfg->printnum), "int");
                    break;

                case 'e':
                    i = mcx_readarg(argc, argv, i, &(cfg->minenergy), "float");
                    break;

                case 'U':
                    i = mcx_readarg(argc, argv, i, &(cfg->isnormalized), "char");
                    break;

                case 'R':
                    i = mcx_readarg(argc, argv, i, &(cfg->sradius), "float");
                    break;

                case 'u':
                    i = mcx_readarg(argc, argv, i, &(cfg->unitinmm), "float");
                    break;

                case 'l':
                    if (i + 1 < argc && mcx_isnulllog(argv[i + 1])) { /* -l none: silence the log */
                        issavelog = -2;
                        i++;
                        break;
                    }

                    i = mcx_readarg(argc, argv, i, &issavelog, "char");
                    break;

                case 'L':
                    cfg->isgpuinfo = 2;
                    break;

                case 'I':
                    cfg->isgpuinfo = 1;
                    break;

                case 'G':

                    /* a 0/1 mask or a device name pattern ("4070", "titan:2"), else a device number */
                    if (i + 1 < argc && (mcx_isbinstr(argv[i + 1]) || !mcx_isdeviceindex(argv[i + 1]))) {
                        i = mcx_readstrarg(argc, argv, i, cfg->deviceid, sizeof(cfg->deviceid));
                        break;
                    } else {
                        i = mcx_readarg(argc, argv, i, &(cfg->gpuid), "int");
                        memset(cfg->deviceid, '0', MAX_DEVICE);

                        if (cfg->gpuid > 0 && cfg->gpuid < MAX_DEVICE) {
                            cfg->deviceid[cfg->gpuid - 1] = '1';
                        } else {
                            MCX_ERROR(-2, T_("GPU ID can not be more than 256"));
                        }

                        break;
                    }

                case 'W':
                    i = mcx_readarg(argc, argv, i, cfg->workload, "floatlist");
                    break;

                case 'z':
                    i = mcx_readarg(argc, argv, i, &(cfg->issrcfrom0), "char");
                    break;

                case 'M':
                    i = mcx_readarg(argc, argv, i, &(cfg->isdumpmask), "char");
                    break;

                case 'Y':
                    i = mcx_readarg(argc, argv, i, &(cfg->replaydet), "int");
                    break;

                case 'H':
                    i = mcx_readarg(argc, argv, i, &(cfg->maxdetphoton), "int");
                    break;

                case 'P':
                    if (i + 1 < argc) {
                        len = strlen(argv[i + 1]);

                        if (cfg->shapedata) {
                            free(cfg->shapedata);
                        }

                        cfg->shapedata = (char*)calloc(1, len + 1); /* keep the terminating NUL */
                        memcpy(cfg->shapedata, argv[++i], len);
                    } else {
                        MCX_ERROR(-1, T_("json shape constructs are expected after -P"));
                    }

                    break;

                case 'j':
                    if (i + 1 < argc) {
                        len = strlen(argv[i + 1]);

                        if (cfg->extrajson) {
                            free(cfg->extrajson);
                        }

                        cfg->extrajson = (char*)calloc(1, len + 1);
                        memcpy(cfg->extrajson, argv[++i], len);
                    } else {
                        MCX_ERROR(-1, T_("json fragment is expected after --json"));
                    }

                    break;

                case 'A':
                    i = mcx_readarg(argc, argv, i, &(cfg->autopilot), "char");
                    break;

                case 'E':
                    if (i < argc - 1 && (strstr(argv[i + 1], ".mch") != NULL || strstr(argv[i + 1], ".jdt") != NULL || strstr(argv[i + 1], ".jdat") != NULL || strstr(argv[i + 1], ".jdb") != NULL) ) { /*give an mch file to initialize the seed*/
                        i = mcx_readstrarg(argc, argv, i, cfg->seedfile, sizeof(cfg->seedfile));
                        cfg->seed = SEED_FROM_FILE;
                    } else {
                        i = mcx_readarg(argc, argv, i, &(cfg->seed), "int");
                    }

                    break;

                case 'O': {
                    /* outputtype is a single char: the letter typed, then
                       mcx_lookupindex turns it into an index in place */
                    char otype[MAX_SESSION_LENGTH];
                    i = mcx_readstrarg(argc, argv, i, otype, sizeof(otype));
                    cfg->outputtype = otype[0];
                }

                if (mcx_lookupindex(&(cfg->outputtype), outputtype)) {
                    MCX_ERROR(-2, T_("the specified output data type is not recognized"));
                }

                break;

                case 'k':
                    i = mcx_readarg(argc, argv, i, &(cfg->voidtime), "int");
                    break;

                case 'V':
                    i = mcx_readarg(argc, argv, i, &(cfg->isspecular), "char");
                    break;

                case 'v':
                    mcx_version(cfg);
                    break;

                case 'D':
                    if (i + 1 < argc && isalpha(argv[i + 1][0]) ) {
                        cfg->debuglevel = mcx_parsedebugopt(argv[++i], debugflag);
                    } else {
                        i = mcx_readarg(argc, argv, i, &(cfg->debuglevel), "int");
                    }

                    break;

                case 'K':
                    if (i + 1 < argc && isalpha(argv[i + 1][0]) ) {
                        cfg->mediabyte = mcx_keylookup(argv[++i], mediaformat);

                        if (cfg->mediabyte == -1) {
                            MCX_ERROR(-1, T_("Unsupported media format"));
                        }

                        cfg->mediabyte = mediaformatid[cfg->mediabyte];
                    } else {
                        i = mcx_readarg(argc, argv, i, &(cfg->mediabyte), "int");
                    }

                    break;

                case 'F':
                    if (i + 1 >= argc) {
                        MCX_ERROR(-1, T_("incomplete input"));
                    }

                    if ((cfg->outputformat = mcx_keylookup(argv[++i], outputformat)) < 0) {
                        MCX_ERROR(-2, T_("the specified output data type is not recognized"));
                    }

                    break;

                case 'x':
                    i = mcx_readarg(argc, argv, i, &(cfg->issaveexit), "char");

                    if (cfg->issaveexit) {
                        cfg->issavedet = 1;
                    }

                    break;

                case 'X':
                    i = mcx_readarg(argc, argv, i, &(cfg->issaveref), "char");

                    if (cfg->issaveref) {
                        cfg->issaveref = 1;
                    }

                    break;

                case 'Z':
                    if (i + 1 < argc && isalpha(argv[i + 1][0]) ) {
                        cfg->zipid = mcx_keylookup(argv[++i], zipformat);
                    } else {
                        i = mcx_readarg(argc, argv, i, &(cfg->zipid), "int");
                    }

                    {
                        /* an index into zipformat[]: an unknown name is -1, and a
                           number was used unchecked */
                        int nzip = 0;

                        while (zipformat[nzip][0] != '\0') {
                            nzip++;
                        }

                        if (cfg->zipid < 0 || cfg->zipid >= nzip) {
                            MCX_ERROR(-1, "unsupported compression method given to -Z/--zip");
                        }

                        if (!mcx_hascodec(zipformat[cfg->zipid])) {
                            MCX_ERROR(-1, "this mcx does not include the compression method given to -Z/--zip (lzip and lzma are not built in)");
                        }
                    }

                    break;

                case 'w':
                    if (i + 1 < argc && isalpha(argv[i + 1][0]) ) {
                        cfg->savedetflag = mcx_parsedebugopt(argv[++i], saveflag);
                    } else {
                        i = mcx_readarg(argc, argv, i, &(cfg->savedetflag), "int");
                    }

                    break;

                case 'y':
                    if (i + 1 < argc && isalpha((int)argv[i + 1][0]) ) {
                        int idx = mcx_keystartwith(argv[++i], languagename);

                        if (idx == -1) {
                            MCX_FPRINTF(cfg->flog, "Unsupported language ID (%s), fallback to default\n", argv[i]);
                        } else {
                            if (mcx_setlang(translations[idx])) {
                                MCX_FPRINTF(cfg->flog, "Warning: failed to parse language data for '%s'\n", languagename[idx]);
                            }
                        }

                    } else {
                        MCX_FPRINTF(cfg->flog, "%s: \n", T_("Built-in languages"));

                        for (int i = 0; i < MAX_MCX_LANG && languagename[i] && languagename[i][0]; i++) {
                            MCX_FPRINTF(cfg->flog, "\t%s\t%s\n", languagename[i], mcx_langname(translations[i]));
                        }

                        mcx_setlang(NULL);

                        exit(0);
                    }

                    break;

                case 'Q':
                    if (i + 1 < argc && isalpha((int)argv[i + 1][0]) ) {
                        int idx = mcx_keylookup(argv[++i], benchname);

                        if (idx == -1) {
                            MCX_ERROR(-1, T_("Unsupported bechmark."));
                        }

                        isinteractive = 0;
                        jsoninput = (char*)benchjson[idx];
                    } else {
                        MCX_FPRINTF(cfg->flog, "%s: \n", T_("Built-in benchmarks"));

                        for (int i = 0; i < sizeof(benchname) / sizeof(char*) - 1; i++) {
                            MCX_FPRINTF(cfg->flog, "\t%s\n", benchname[i]);
                        }

                        exit(0);
                    }

                    break;

                case 'N':
                    if (i == argc - 1 || argv[i + 1][0] == '-' || argv[i + 1][0] == '{' || strchr(argv[i + 1], '=')) {
                        char* jbuf = NULL;

                        if (i < argc - 1 && argv[i + 1][0] == '{') {
                            char cmd[MAX_PATH_LENGTH] = "curl -s -X POST -H 'Content-Type: application/json' -d ";
                            sprintf(cmd + strlen(cmd), "'%s' \"https://neurojson.io:7777/mcx/_find\"", argv[i + 1]);
                            runcommand(cmd, "", &jbuf);
                        } else if (i < argc - 1 && strchr(argv[i + 1], '=')) {
                            char cmd[MAX_PATH_LENGTH] = "curl -s -X GET 'https://neurojson.io:7777/mcx/_all_docs?";
                            sprintf(cmd + strlen(cmd), "%s'", argv[i + 1]);
                            runcommand(cmd, "", &jbuf);
                        } else {
                            runcommand("curl -s -X POST -H 'Content-Type: application/json' -d '{\"selector\": {\"Session\": {\"$gt\": null}},\"fields\": [\"_id\"],\"limit\":50}' \"https://neurojson.io:7777/mcx/_find\"", "", &jbuf);
                        }

                        mcx_printnetlist(jbuf);
                        free(jbuf);
                        exit(0);
                    } else {
                        if (strstr(argv[i + 1], "http") == argv[i + 1]) {
                            runcommand("curl -s -X GET ", argv[i + 1], &jsoninput);
                        } else if (strchr(argv[i + 1], '/')) {
                            runcommand("curl -s -X GET https://neurojson.io:7777/", argv[i + 1], &jsoninput);
                        } else {
                            runcommand("curl -s -X GET https://neurojson.io:7777/mcx/", argv[i + 1], &jsoninput);
                        }

                        isinteractive = 2;
                    }

                    break;

                case '-':  /*additional verbose parameters*/
                    if (strcmp(argv[i] + 2, "maxvoidstep") == 0) {
                        i = mcx_readarg(argc, argv, i, &(cfg->maxvoidstep), "int");
                    } else if (strcmp(argv[i] + 2, "maxjumpdebug") == 0) {
                        i = mcx_readarg(argc, argv, i, &(cfg->maxjumpdebug), "int");
                    } else if (strcmp(argv[i] + 2, "gscatter") == 0) {
                        i = mcx_readarg(argc, argv, i, &(cfg->gscatter), "int");
                    } else if (strcmp(argv[i] + 2, "faststep") == 0) {
                        i = mcx_readarg(argc, argv, i, &(cfg->faststep), "char");
                    } else if (strcmp(argv[i] + 2, "root") == 0) {
                        i = mcx_readstrarg(argc, argv, i, cfg->rootpath, sizeof(cfg->rootpath));
                    } else if (strcmp(argv[i] + 2, "dumpjson") == 0) {
                        cfg->jsonfile[0] = '-';

                        /* --dumpjson followed by nothing or another option prints to stdout, by a number
                           selects the dump mode, and by anything else (including an absolute or ./ path,
                           which used to be read as a number and silently ignored) names the output file */
                        if (i + 1 >= argc || (argv[i + 1][0] == '-' && argv[i + 1][1] != '\0')) {
                            cfg->isdumpjson = 1;
                        } else if (!isdigit((int)(argv[i + 1][0]))) {
                            cfg->isdumpjson = 1;
                            snprintf(cfg->jsonfile, sizeof(cfg->jsonfile), "%s", argv[i + 1]); /* memcpy of MAX_PATH_LENGTH left no terminator */
                            i++;
                        } else {
                            i = mcx_readarg(argc, argv, i, &(cfg->isdumpjson), "char");
                        }
                    } else if (strcmp(argv[i] + 2, "reflectin") == 0) {
                        i = mcx_readarg(argc, argv, i, &(cfg->isrefint), "char");
                    } else if (strcmp(argv[i] + 2, "atomic") == 0) {
                        int isatomic = 1;
                        i = mcx_readarg(argc, argv, i, &(isatomic), "char");

                        if (!isatomic) {
                            MCX_FPRINTF(cfg->flog, S_RED "WARNING: --atomic 0 is deprecated and ignored; non-atomic accumulation raced and lost up to 60%% of the deposited energy on modern GPUs at no speed benefit\n" S_RESET);
                        }
                    } else if (strcmp(argv[i] + 2, "srcid") == 0) {
                        i = mcx_readarg(argc, argv, i, &(cfg->srcid), "int");
                    } else if (strcmp(argv[i] + 2, "trajstokes") == 0) {
                        i = mcx_readarg(argc, argv, i, &(cfg->istrajstokes), "char");
                    } else if (strcmp(argv[i] + 2, "jdata") == 0) {
                        if (i + 1 >= argc || mcx_parsejdataopt(argv[++i], cfg)) {
                            MCX_ERROR(-1, "--jdata needs key=value settings: level, thread, chunk, index, const, shuffle, min, align");
                        }
                    } else if (strcmp(argv[i] + 2, "internalsrc") == 0) {
                        i = mcx_readarg(argc, argv, i, &(cfg->internalsrc), "char");
                    } else {
                        MCX_FPRINTF(cfg->flog, "%s: --%s\n", T_("unknown verbose option"), argv[i] + 2);
                    }

                    break;

                default:
                    MCX_FPRINTF(cfg->flog, "%s: %s", T_("Command option"), argv[i]);
                    MCX_ERROR(-2, T_("unknown short option"));
                    break;
            }
        }

        i++;
    }

    if (issavelog == 0) {
        cfg->printnum = -1;
    }

    if (issavelog == -2) { /* -l none (or NUL, /dev/null): nothing is printed, not even the progress bar */
#ifdef _WIN32
        cfg->flog = fopen("NUL", "wt");
#else
        cfg->flog = fopen("/dev/null", "wt");
#endif

        if (cfg->flog == NULL) {
            cfg->flog = stdout;
        }

        mcx_lognull = 1;
    }

    if (issavelog > 0) {
        sprintf(logfile, "%s.log", (strlen(cfg->session) ? cfg->session : T_("unnamed")));
        cfg->flog = fopen(logfile, "wt");

        if (cfg->flog == NULL) {
            cfg->flog = stdout;
            MCX_FPRINTF(cfg->flog, "%s\n", T_("unable to save to log file, will print from stdout"));
        }
    }

    /* the replay-only output types are checked by mcx_preprocess, once the input file and --json have set the seed and omega */
    if (cfg->isgpuinfo != 2) { /*print gpu info only*/
        if (isinteractive == 2 && jsoninput) {
            mcx_readconfig(jsoninput, cfg);
            free(jsoninput);
        } else if (isinteractive) {
            mcx_readconfig((char*)"", cfg);
        } else if (jsoninput) {
            mcx_readconfig(jsoninput, cfg);
        } else {
            mcx_readconfig(filename, cfg);
        }

        if (cfg->extrajson) {
            void* jroot = mcx_jsonparse(cfg->extrajson);

            if (jroot) {
                cfg->extrajson[0] = '_';
                mcx_loadjson(jroot, cfg);
                mcx_jsonfree(jroot);
            } else {
                MCX_ERROR(-1, T_("invalid json fragment following --json"));
            }
        }

        mcx_preprocess(cfg);
    }

    if (cfg->isdumpjson == 1) {
        mcx_savejdata(cfg->jsonfile, cfg);
        exit(0);
    }
}

#endif

/**
 * @brief Parse the debug flag in the letter format
 *
 * The debug flag following the -D can be either a string format, or numerical format.
 * This function converts the string debug flags into number format
 *
 * @param[in] debugopt: string following the -D parameter
 * @param[out] debugflag: the numerical format of the debug flag
 */

int mcx_parsedebugopt(char* debugopt, const char* debugflag) {
    char* c = debugopt, *p;
    int debuglevel = 0;

    while (*c) {
        p = strchr(debugflag, ((*c <= 'z' && *c >= 'a') ? *c - 'a' + 'A' : *c) );

        if (p != NULL) {
            debuglevel |= (1 << (p - debugflag));
        }

        c++;
    }

    return debuglevel;
}

/**
 * @brief Look up a string in a string list and return the index
 *
 * @param[in] origkey: string to be looked up
 * @param[out] table: the dictionary where the string is searched
 * @return if found, return the index of the string in the dictionary, otherwise -1.
 */

int mcx_keylookup(char* origkey, const char* table[]) {
    int i = 0;
    char* key = malloc(strlen(origkey) + 1);
    memcpy(key, origkey, strlen(origkey) + 1);

    while (key[i]) {
        key[i] = tolower(key[i]);
        i++;
    }

    i = 0;

    while (table[i] && table[i][0] != '\0') {
        if (strcmp(key, table[i]) == 0) {
            free(key);
            return i;
        }

        i++;
    }

    free(key);
    return -1;
}

/**
 * @brief Look up a string in a string list and return the index
 *
 * @param[in] origkey: string to be looked up
 * @param[out] table: the dictionary where the string is searched
 * @return if found, return the index of the string in the dictionary, otherwise -1.
 */

int mcx_keystartwith(char* origkey, const char* table[]) {
    int i = 0;
    char* key = malloc(strlen(origkey) + 1);
    memcpy(key, origkey, strlen(origkey) + 1);

    if (strlen(origkey) > 2 && key[2] == '-') {
        key[2] = '_';
    }

    while (key[i]) {
        key[i] = tolower(key[i]);
        i++;
    }

    i = 0;

    while (table[i] && table[i][0] != '\0') {
        if (strstr(table[i], key)) {
            free(key);
            return i;
        }

        i++;
    }

    free(key);
    return -1;
}

/**
 * @brief Look up a single character in a string
 *
 * @param[in] key: character to be looked up
 * @param[out] index: the dictionary string where the char is searched
 * @return if found, return 0; otherwise, return 1
 */

int mcx_lookupindex(char* key, const char* index) {
    int i = 0;

    while (index[i] != '\0') {
        if (tolower(*key) == index[i]) {
            *key = i;
            return 0;
        }

        i++;
    }

    return 1;
}

/**
 * @brief Print MCX software version
 *
 * @param[in] cfg: simulation configuration
 */

void mcx_version(Config* cfg) {
    const char ver[] = "$Rev::      $ " MCX_VERSION;
    uint v = 0;
    sscanf(ver, "$Rev::%x", &v);
    MCX_FPRINTF(cfg->flog, "%s:\t%x\nVersion:\t%s\nMajor:\t\t%d\nMinor:\t\t%d\n", T_("MCX Revision"), v, MCX_VERSION, MCX_VERSION_MAJOR, MCX_VERSION_MINOR);
    exit(0);
}

/**
 * @brief Test if a string contains only '0' and '1'
 *
 * @param[in] str: string to be tested
 */

int mcx_isbinstr(const char* str) {
    int i, len = strlen(str);

    if (len == 0) {
        return 0;
    }

    for (i = 0; i < len; i++)
        if (str[i] != '0' && str[i] != '1') {
            return 0;
        }

    return 1;
}

/**
 * @brief Test if a -G/cfg.gpuid string selects a device by its name
 *
 * Besides a device number and a string of 0s and 1s (a mask of the devices to
 * use), -G/cfg.gpuid accepts a device name pattern "name" or "name:N": the
 * first, or the N-th (1-based), device whose name contains "name", ignoring
 * case, in the order -L lists them, e.g. "4070", "titan:2" or "radeon"
 *
 * @param[in] str: the string to be tested, such as cfg->deviceid
 * @return 1 if the string is a device name pattern, 0 if it is a 0/1 mask or empty
 */

int mcx_isdevicename(const char* str) {
    int i;

    /* a mask is not always terminated within MAX_DEVICE, and once the devices are
       selected, cfg->deviceid holds their 1-based numbers, which are not printable */
    for (i = 0; i < MAX_DEVICE && str[i]; i++)
        if (str[i] != '0' && str[i] != '1' && isprint((unsigned char)str[i])) {
            return 1;
        }

    return 0;
}

/**
 * @brief Test if a -G command line value is a device number
 *
 * An integer from -MAX_DEVICE to MAX_DEVICE is a device number (-1: the CPU,
 * where supported); a larger one, such as 4070, is a device name pattern
 *
 * @param[in] str: the -G value
 */

int mcx_isdeviceindex(const char* str) {
    char* end = NULL;
    long id;

    if (str == NULL || str[0] == '\0') {
        return 1;  /* let the number parser report the missing value */
    }

    id = strtol(str, &end, 10);
    return (*end == '\0' && id >= -MAX_DEVICE && id <= MAX_DEVICE);
}

/**
 * @brief Read the device name and the match number N of a device name pattern
 *
 * @param[in] pattern: the device name pattern "name" or "name:N"
 * @param[out] namelen: the length of the name, the text before the last ':'
 * @return N, or 1 if the pattern has no ':N'
 */

static int mcx_devicenamenth(const char* pattern, size_t* namelen) {
    const char* colon = strrchr(pattern, ':');
    char* end = NULL;
    long nth;

    *namelen = strlen(pattern);

    if (colon == NULL) {
        return 1;
    }

    nth = strtol(colon + 1, &end, 10);

    if (colon[1] == '\0' || *end != '\0' || nth < 1 || nth > MAX_DEVICE) {
        MCX_ERROR(-2, "a device name pattern 'name:N' (-G/gpuid) needs a positive number N after ':'");
    }

    *namelen = colon - pattern;
    return (int)nth;
}

/**
 * @brief Test if a device is the one a device name pattern selects
 *
 * Called for each device, in the order -L lists them
 *
 * @param[in] pattern: the device name pattern "name" or "name:N" (see mcx_isdevicename)
 * @param[in] devname: the name of the device
 * @param[in,out] nmatched: how many devices matched the name so far; 0 before the first device
 * @return 1 if this is the device to use, 0 otherwise
 */

int mcx_devicenamematch(const char* pattern, const char* devname, int* nmatched) {
    size_t len, i, j;
    int nth = mcx_devicenamenth(pattern, &len), found = (len == 0);

    for (i = 0; !found && devname[i]; i++) {
        for (j = 0; j < len && devname[i + j] && tolower((unsigned char)devname[i + j]) == tolower((unsigned char)pattern[j]); j++);

        found = (j == len);
    }

    return (found && ++(*nmatched) == nth);
}

/**
 * @brief Report an error if a device name pattern selected no device
 *
 * @param[in] pattern: the device name pattern "name" or "name:N"
 * @param[in] nmatched: how many devices matched the name, counted by mcx_devicenamematch
 */

void mcx_devicenamecheck(const char* pattern, int nmatched) {
    size_t len;
    char msg[MAX_DEVICE + 128];

    if (nmatched < mcx_devicenamenth(pattern, &len)) {
        if (nmatched == 0) {
            snprintf(msg, sizeof(msg), "no device has '%.*s' in its name (-G/gpuid '%s'); -L lists the devices", (int)len, pattern, pattern);
        } else {
            snprintf(msg, sizeof(msg), "only %d device(s) have '%.*s' in their names, too few for -G/gpuid '%s'; -L lists the devices", nmatched, (int)len, pattern, pattern);
        }

        MCX_ERROR(-2, msg);
    }
}

/**
 * @brief Convert a float to an IEEE 754 half-precision number
 *
 * The mantissa is truncated to 10 bits; values below 2^-14 become denormals,
 * values beyond the half-precision range are clamped to +/-65504.
 *
 * @param[in] input: the float value
 */

static unsigned short mcx_float2half(float input) {
    union {
        float f;
        unsigned int i;
    } f2i;
    unsigned int sign, expo, mant;

    f2i.f = input;
    sign = (f2i.i >> 16) & 0x8000;
    expo = (f2i.i >> 23) & 0xff;
    mant = f2i.i & 0x7fffff;

    if (expo == 0xff) { /*inf or nan*/
        return sign | 0x7c00 | (mant ? 0x200 : 0);
    }

    if (expo <= 112) { /*below the smallest normal half 2^-14: a denormal (between 2^-24 and 2^-14) or 0*/
        if (expo < 101) {
            return sign;
        }

        mant = (mant | 0x800000) >> 12; /*12 bits, including the implicit leading 1*/
        return sign | ((mant >> (114 - expo)) + ((mant >> (113 - expo)) & 1));
    }

    if (expo >= 143) { /*above the largest half, clamp to 65504*/
        return sign | 0x7bff;
    }

    return sign | ((expo - 112) << 10) | (mant >> 13); /*truncate the mantissa to 10 bits*/
}

/**
 * @brief Pack two floats, such as mua and mus, into the two halves of a 32-bit word
 *
 * @param[in] input: the two float values, stored in the lower and upper 16 bits
 */

int mcx_float2half2(float input[2]) {
    /**
     * float to half conversion, see
     * https://stackoverflow.com/questions/3026441/float32-to-float16/5587983#5587983
     * https://gamedev.stackexchange.com/a/17410  (for denorms)
     */
    unsigned int packed = mcx_float2half(input[0]) | ((unsigned int)mcx_float2half(input[1]) << 16);

    if (packed == 0) { /*avoid being detected as a 0-label voxel, setting mus=EPS_fp16, only happens for _AS, not ASGN as n will never be 0*/
        packed = 0x00010000;
    }

    if (packed == SIGN_BIT) { /*avoid being detected as a 0-label voxel, setting mus=EPS_fp16, , only happens for _AS, not ASGN as n will never be 0*/
        packed = 0;
    }

    return packed;
}

/**
 * @brief Convert an IEEE 754 half-precision number to a float, the inverse of mcx_float2half2
 *
 * @param[in] h: the 16-bit half-precision number
 */

float mcx_half2float(unsigned short h) {
    union {
        unsigned int i;
        float f;
    } u;
    unsigned int sign = ((unsigned int)(h & 0x8000u)) << 16, expo = (h >> 10) & 0x1f, mant = h & 0x3ff;

    if (expo == 0) {
        if (mant == 0) {
            u.i = sign;
            return u.f;
        }

        while (!(mant & 0x400)) { /* normalize a denormal */
            mant <<= 1;
            expo--;
        }

        expo++;
        mant &= 0x3ff;
    } else if (expo == 31) {
        u.i = sign | 0x7f800000u | (mant << 13);
        return u.f;
    }

    u.i = sign | ((expo + 112) << 23) | (mant << 13);
    return u.f;
}



#ifndef MCX_CONTAINER

/**
 * @brief Run MCX simulations from a JSON input in a persistent session
 *
 * @param[in] jsonstr: a string in the JSON format, the content of the .json input file
 */

int mcx_run_from_json(char* jsonstr) {
    Config  mcxconfig;            /** mcxconfig: structure to store all simulation parameters */
    GPUInfo* gpuinfo = NULL;      /** gpuinfo: structure to store GPU information */
    unsigned int activedev = 0;   /** activedev: count of total active GPUs to be used */

    mcx_initcfg(&mcxconfig);
    mcx_readconfig(jsonstr, &mcxconfig);

    if (!(activedev = mcx_list_gpu(&mcxconfig, &gpuinfo))) {
        MCX_ERROR(-1, T_("No GPU device found"));
    }

#ifdef _OPENMP
    omp_set_num_threads(activedev);
    #pragma omp parallel
    {
#endif
        mcx_run_simulation(&mcxconfig, gpuinfo);
#ifdef _OPENMP
    }
#endif

    mcx_cleargpuinfo(&gpuinfo);
    mcx_clearcfg(&mcxconfig);
    return 0;
}

#endif

/**
 * @brief Print MCX output header
 *
 * @param[in] cfg: simulation configuration
 */

void mcx_printheader(Config* cfg) {
    if (cfg->printnum >= 0 ) {
        if (strcmp(T_("_MCX_BANNER_"), "_MCX_BANNER_")) {
            MCX_FPRINTF(cfg->flog, "%s", T_("_MCX_BANNER_"));
        } else {
            MCX_FPRINTF(cfg->flog, S_MAGENTA"\
###############################################################################\n\
#                      Monte Carlo eXtreme (MCX) -- CUDA                      #\n\
#          Copyright (c) 2009-2026 Qianqian Fang <q.fang at neu.edu>          #\n\
#" S_BLUE "                https://mcx.space/  &  https://neurojson.io                  " S_MAGENTA "#\n\
#                                                                             #\n\
# Computational Optics & Translational Imaging (COTI) Lab- " S_BLUE "https://fanglab.org" S_MAGENTA "#\n\
#   Department of Bioengineering, Northeastern University, Boston, MA, USA    #\n\
###############################################################################\n\
#    The MCX Project is funded by the NIH/NIGMS under grant R01-GM114365      #\n\
###############################################################################\n\
#  Open-source codes and reusable scientific data are essential for research, #\n\
# MCX proudly developed human-readable JSON-based data formats for easy reuse.#\n\
#                                                                             #\n\
#Please visit our free scientific data sharing portal at " S_BLUE "https://neurojson.io " S_MAGENTA "#\n\
# and consider sharing your public datasets in standardized JSON/JData format #\n" S_RESET);
        }

        MCX_FPRINTF(cfg->flog, S_MAGENTA"\
###############################################################################\n\
$Rev::      $ " S_GREEN MCX_VERSION S_MAGENTA  " $Date::                       $ by $Author::             $\n\
###############################################################################\n" S_RESET);
    }
}

/**
 * @brief Print MCX help information
 *
 * @param[in] cfg: simulation configuration structure
 * @param[in] exename: path and name of the mcx executable
 */

void mcx_usage(Config* cfg, char* exename) {
    mcx_printheader(cfg);
    printf("\n\
usage: %s <param1> <param2> ...\n\
where possible parameters include (the first value in [*|*] is the default)\n\
\n"S_BOLD S_CYAN"\
== Required option ==\n" S_RESET"\
 -f config     (--input)       read an input file in the .json format,if config\n\
                               string starts with '{',it is parsed as an inline\n\
                               JSON input file; if -f is followed by nothing or\n\
                               a single '-', it reads input from stdin via pipe\n\
      or\n\
 -Q/--bench [cube60, skinvessel,...] run a built-in benchmark specified by name\n\
                               run -Q without parameter to get a list\n\
 -N benchmark  (--net)         get benchmark from NeuroJSON.io, -N only to list\n\
                               benchmark can be dataset URL,or dbname/benchname\n\
                               requires 'curl', install from https://curl.se/\n\
\n"S_BOLD S_CYAN"\
== MC options ==\n" S_RESET"\
 -n [0|int]    (--photon)      total photon number (exponential form accepted)\n\
                               max accepted value:9.2234e+18 on 64bit systems\n\
 -r [1|+/-int] (--repeat)      if positive, repeat by r times,total= #photon*r\n\
                               if negative, divide #photon into r subsets\n\
 -b [1|0]      (--reflect)     1 to reflect photons at ext. boundary;0 to exit\n\
 -B '______'   (--bc)          per-face boundary condition (BC), 6 letters for\n\
    /case insensitive/         bounding box faces at -x,-y,-z,+x,+y,+z axes;\n\
                               overwrite -b if given. \n\
                               each letter can be one of the following:\n\
                               '_': undefined, fallback to -b\n\
                               'r': like -b 1, Fresnel reflection BC\n\
                               'a': like -b 0, total absorption BC\n\
                               'm': mirror or total reflection BC\n\
                               'c': cyclic BC, enter from opposite face\n\
\n\
                               if input contains additional 6 letters,\n\
                               the 7th-12th letters can be:\n\
                               '0': do not use this face to detect photon, or\n\
                               '1': use this face for photon detection (-d 1)\n\
                               the order of the faces for letters 7-12 is \n\
                               the same as the first 6 letters\n\
                               eg: --bc ______010 saves photons exiting at y=0\n\
 -u [1.|float] (--unitinmm)    defines the length unit for the grid edge\n\
 -U [1|0|2]    (--normalize)   1 to normalize flux to unitary; 0 save raw;\n\
                               2 behaves as 1, except in replay mode, where\n\
                               the normalization by the total detected weight\n\
                               is skipped and only the unit conversion applies\n\
 -E [1648335518|int|mch](--seed) set rand-number-generator seed, -1 to generate\n\
                               if an mch file is followed, MCX \"replays\" \n\
                               the detected photon; the replay mode can be used\n\
                               to calculate the mua/mus Jacobian matrices\n\
 -z [0|1]      (--srcfrom0)    1 volume origin is [0 0 0]; 0: origin at [1 1 1]\n\
 -k [1|0]      (--voidtime)    when src is outside, 1 enables timer inside void\n\
 -Y [0|int]    (--replaydet)   replay only the detected photons from a given \n\
                               detector (det ID starts from 1), used with -E \n\
                               if 0, replay all detectors and sum all Jacobians\n\
                               if -1, replay all detectors and save separately\n\
 -V [0|1]      (--specular)    1 source located in the background,0 inside mesh\n\
 -e [0.|float] (--minenergy)   minimum energy level to trigger Russian roulette\n\
 -g [1|int]    (--gategroup)   number of maximum time gates per run\n\
\n"S_BOLD S_CYAN"\
== GPU options ==\n" S_RESET"\
 -L            (--listgpu)     print GPU information only\n\
 -t [16384|int](--thread)      total thread number\n\
 -T [64|int]   (--blocksize)   thread number per block\n\
 -A [1|int]    (--autopilot)   1 let mcx decide thread/block size, 0 use -T/-t\n\
                               1 also dispatches photons dynamically, so runs\n\
                               with the same seed agree statistically but not\n\
                               bit-wise; 2 picks the sizes as 1 does but splits\n\
                               photons statically, so a run is reproduced on the\n\
                               same GPU model; 0 reproduces it on any GPU\n\
 -G [0|int]    (--gpu)         specify which GPU to use, list GPU by -L; 0 auto\n\
      or\n\
 -G '1101'     (--gpu)         using multiple devices (1 enable, 0 disable)\n\
      or\n\
 -G 'name:N'   (--gpu)         the N-th device (':N' omitted: the first) whose\n\
                               name contains 'name', ignoring case, e.g.\n\
                               -G 4070, -G titan:2; -L lists the device names\n\
 -W '50,30,20' (--workload)    workload for active devices; normalized by sum\n\
 -I            (--printgpu)    print GPU information and run program\n\
 --atomic [1|0]                deprecated and ignored; atomic accumulation is\n\
                               always used, non-atomic mode raced and lost data\n\
\n"S_BOLD S_CYAN"\
== Input options ==\n" S_RESET"\
 -P '{...}'    (--shapes)      a JSON string for additional shapes in the grid.\n\
                               only the root object named 'Shapes' is parsed \n\
                               and added to the existing domain defined via -f \n\
                               or --bench\n\
 -j '{...}'    (--json)        a JSON string for modifying all input settings.\n\
                               this input can be used to modify all existing \n\
                               settings defined by -f or --bench\n\
 -K [1|int|str](--mediabyte)   volume data format, use either a number or a str\n\
       voxel binary data layouts are shown in {...}, where [] for byte,[i:]\n\
       for 4-byte integer, [s:] for 2-byte short, [h:] for 2-byte half float,\n\
       [f:] for 4-byte float; on Little-Endian systems, least-sig. bit on left\n\
                               1 or byte: 0-128 tissue labels\n\
                               2 or short: 0-65535 (max to 4000) tissue labels\n\
                               4 or integer: integer tissue labels \n\
                              96 or asgn_float: mua/mus/g/n 4xfloat format\n\
                                {[f:mua][f:mus][f:g][f:n]}\n\
                              97 or svmc: split-voxel MC 8-byte format\n\
                                {[n.z][n.y][n.x][p.z][p.y][p.x][upper][lower]}\n\
                              98 or mixlabel: label1+label2+label1_percentage\n\
                                {[label1][label2][s:0-32767 label1 percentage]}\n\
                              99 or labelplus: 32bit composite voxel format\n\
                                {[h:mua/mus/g/n][s:(B15-16:0/1/2/3)(label)]}\n\
                             100 or muamus_float: 2x 32bit floats for mua/mus\n\
                                {[f:mua][f:mus]}; g/n from medium type 1\n\
                             101 or mua_float: 1 float per voxel for mua\n\
                                {[f:mua]}; mus/g/n from medium type 1\n\
                             102 or muamus_half: 2x 16bit float for mua/mus\n\
                                {[h:mua][h:mus]}; g/n from medium type 1\n\
                             103 or asgn_byte: 4-byte gray-levels for mua/s/g/n\n\
                                {[mua][mus][g][n]}; 0-255 mixing prop types 1&2\n\
                             104 or muamus_short: 2-short gray-levels for mua/s\n\
                                {[s:mua][s:mus]}; 0-65535 mixing prop types 1&2\n\
       when formats 99 or 102 is used, the mua/mus values in the input volume\n\
       binary data must be pre-scaled by voxel size (unitinmm) if it is not 1.\n\
       pre-scaling is not needed when using these 2 formats in mcxlab/pmcx\n\
 -a [0|1]      (--array)       1 for C array (row-major); 0 for Matlab array\n\
\n"S_BOLD S_CYAN"\
== Output options ==\n" S_RESET"\
 -s sessionid  (--session)     a string to label all output file names\n\
 -O [X|XFEJPMRLSTBADCUVWQ](--outputtype) X - output flux, F - fluence, E - energy\n\
    /case insensitive/         J - Jacobian (replay mode),   P - scattering, \n\
                               event counts at each voxel (replay mode only)\n\
                               M - momentum transfer; L - total pathlength\n\
                               R - RF/FD mua Jacobian (replay, needs -E)\n\
                                   or RF forward complex fluence (forward,\n\
                                   without -E, needs omega); output is complex\n\
                               S - RF/FD mus Jacobian (replay mode only)\n\
                               T - time-of-flight*path;B - time-of-flight*nscat\n\
                               A - adjoint mua Jacobian (needs detpos+detdir)\n\
                               D - adjoint D-coeff Jacobian (needs detpos+dir)\n\
                               U - adjoint mus Jacobian (grad*grad*3*D^2*(1-g))\n\
                               V - adjoint mus' Jacobian (grad*grad*3*D^2)\n\
                               W - dual adjoint [J_mua,J_D] pair in 1 session\n\
                               Q - dual adjoint [J_mua,J_mus'] pair in 1 session\n\
 -d [1|0-3]    (--savedet)     1 to save photon info at detectors; 0 not save\n\
                               2 reserved, 3 terminate simulation when detected\n\
                               photon buffer is filled\n\
 -w [DP|DSPMXVW](--savedetflag)a string controlling detected photon data fields\n\
    /case insensitive/         1 D  output detector ID (1)\n\
                               2 S  output partial scat. even counts (#media)\n\
                               4 P  output partial path-lengths (#media)\n\
                               8 M  output momentum transfer (#media)\n\
                              16 X  output exit position (3)\n\
                              32 V  output exit direction (3)\n\
                              64 W  output initial weight (1)\n\
      combine multiple items by using a string,or add selected numbers together\n\
      by default, mcx only saves detector ID and partial-path data\n\
 -x [0|1]      (--saveexit)    1 to save photon exit positions and directions\n\
                               setting -x to 1 also implies setting '-d' to 1.\n\
                               same as adding 'XV' to -w.\n\
 -X [0|1]      (--saveref)     1 to save diffuse reflectance at the air-voxels\n\
                               right outside of the domain; if non-zero voxels\n\
                               appear at the boundary, pad 0s before using -X\n\
 -m [0|1]      (--momentum)    1 to save photon momentum transfer,0 not to save\n\
                               same as adding 'M' to the -w flag\n\
 -q [0|1]      (--saveseed)    1 to save photon RNG seed for replay; 0 not save\n\
 -M [0|1]      (--dumpmask)    1 to dump detector volume masks; 0 do not save\n\
                               (-F jnii/bnii: slabelac-compressed unless -Z is set)\n\
 -H [1000000] (--maxdetphoton) max number of detected photons\n\
 -S [1|0]      (--save2pt)     1 to save the flux field; 0 do not save\n\
 -F [jnii|...](--outputformat) fluence data output format:\n\
                               mc2 - MCX mc2 format (binary 32bit float)\n\
                               jnii - JNIfTI format (https://neurojson.org)\n\
                               bnii - Binary JNIfTI (https://neurojson.org)\n\
                               nii - NIfTI format\n\
                               hdr - Analyze 7.5 hdr/img format\n\
                               tx3 - GL texture data for rendering (GL_RGBA32F)\n\
    the bnii/jnii formats support compression (-Z) and generate small files\n\
    load jnii (JSON) and bnii (BJData) files using below lightweight libs:\n\
      MATLAB/Octave: JNIfTI toolbox   https://neurojson.org/download/jnifty\n\
      MATLAB/Octave: JSONLab toolbox  https://neurojson.org/download/jsonlab\n\
      Python:        PyJData:         https://neurojson.org/download/pyjdata\n\
      JavaScript:    JSData:          https://neurojson.org/download/jsdata\n\
 -Z [zlib|...] (--zip)         set compression method if -F jnii/bnii or --dumpjson\n\
                               is used (when saving data to JSON/JNIfTI format)\n\
                               0 zlib: zip format (moderate compression,fast) \n\
                               1 gzip: gzip format (compatible with *.gz)\n\
                               2 base64: base64 encoding with no compression\n\
                               5 lz4: LZ4 format (low compression,extrem. fast)\n\
                               6 lz4hc: LZ4HC format(moderate compression,fast)\n\
                               (3 lzip and 4 lzma are not built into this mcx)\n\
 --jdata 'key=val,...'         JData encoding of saved arrays (with -Z); keys:\n\
                               level=0-9  compression level (0: the default)\n\
                               thread=N   threads (0: all cores, at most 8)\n\
                               chunk=0|auto|NxNxN  tiles of a saved volume\n\
                                          (0: one compressed payload, default)\n\
                               index=0|1  save the tile offsets (bnii only)\n\
                               const=0|1  store tiles of one value as a number\n\
                               shuffle=0|-1|N byte-shuffle before compressing\n\
                               min=N      compress arrays of more than N elements\n\
                               align=N    bnii: uncompressed arrays at N bytes\n\
 --dumpjson [-,0,1,'file.json'] export all settings,including volume data using\n\
                               JSON/JData (https://neurojson.org) format for\n\
                               easy sharing; can be reused using -f\n\
                               if followed by nothing or '-', mcx will print\n\
                               the JSON to the console; write to a file if file\n\
                               name is specified; by default, prints settings\n\
                               after pre-processing; '--dumpjson 2' prints \n\
                               raw inputs before pre-processing\n\
\n"S_BOLD S_CYAN"\
== User IO options ==\n" S_RESET"\
 -h            (--help)        print this message\n\
 -y [zh_CN,..] (--lang)        select language, followed by nothing to print\n\
 -v            (--version)     print MCX revision number\n\
 -l [1|0|none] (--log)         1 or no value: messages to <session>.log;\n\
                               0: print them on the screen without the banner;\n\
                               none: print nothing, not even the progress bar\n\
 -i            (--interactive) interactive mode\n\
\n"S_BOLD S_CYAN"\
== Debug options ==\n" S_RESET"\
 -D [0|int]    (--debug)       print debug information (you can use an integer\n\
  or                           or a string by combining the following flags)\n\
 -D [''|RMPT]                  1 R debug RNG\n\
    /case insensitive/         2 M store photon trajectory info\n\
                               4 P print progress bar\n\
                               8 T save trajectory data only, disable flux/detp\n\
      combine multiple items by using a string,or add selected numbers together\n\
\n"S_BOLD S_CYAN"\
== Additional options ==\n" S_RESET"\
 --root         [''|string]    full path to the folder storing the input files\n\
 --gscatter     [1e9|int]      after a photon completes the specified number of\n\
                               scattering events, mcx then ignores anisotropy g\n\
                               and only performs isotropic scattering for speed\n\
 --srcid  [0|-1,0,1,2,..]     -1 simulate multi-source separately;0 all sources\n\
                               together;a positive integer runs a single source\n\
 --internalsrc  [0|1]          set to 1 to skip entry search to speedup launch\n\
 --trajstokes   [0|1]          set to 1 to save Stokes IQUV in trajectory data\n\
 --maxvoidstep  [1000|int]     max distance (in voxel unit) of a photon that\n\
                               can travel before entering the domain, if \n\
                               launched outside (i.e. a widefield source)\n\
 --maxjumpdebug [10000000|int] when trajectory is requested (i.e. -D M),\n\
                               use this parameter to set the maximum positions\n\
                               stored (default: 1e7)\n\
\n"S_BOLD S_CYAN"\
== Example ==\n" S_RESET"\
example: (list built-in benchmarks: -Q/--bench)\n"S_MAGENTA"\
       %s -Q\n" S_RESET"\
or (list supported GPUs on the system: -L/--listgpu)\n"S_MAGENTA"\
       %s -L\n" S_RESET"\
or (use multiple devices - 1st,2nd and 4th GPUs - together with equal load)\n"S_MAGENTA"\
       %s -Q cube60b -n 1e7 -G 1101 -W 10,10,10\n" S_RESET"\
or (use inline domain definition)\n"S_MAGENTA"\
       %s -f input.json -P '{\"Shapes\":[{\"ZLayers\":[[1,10,1],[11,30,2],[31,60,3]]}]}'\n" S_RESET"\
or (use inline json setting modifier)\n"S_MAGENTA"\
       %s -f input.json -j '{\"Optode\":{\"Source\":{\"Type\":\"isotropic\"}}}'\n" S_RESET"\
or (dump simulation in a single json file)\n"S_MAGENTA"\
       %s -Q cube60planar --dumpjson\n" S_RESET"\
or (use -N/--net to browse community-contributed mcx simulations at https://neurojson.io)\n"S_MAGENTA"\
       %s -N\n" S_RESET"\
or (run user-shared mcx simulations, see full list at https://neurojson.org/db/mcx)\n"S_MAGENTA"\
       %s -N aircube60\n" S_RESET"\
or (print in simplified Chinese using -y/--lang)\n"S_MAGENTA"\
       %s -y zh_CN -Q cube60\n" S_RESET"\
or (use -f - to read piped input file modified by shell text processing utilities)\n"S_MAGENTA"\
       %s -Q cube60 --dumpjson | sed -e 's/pencil/cone/g' | %s -f -\n" S_RESET"\
or (download/modify simulations from NeuroJSON.io and run with mcx -f)\n"S_MAGENTA"\
       curl -s -X GET https://neurojson.io:7777/mcx/aircube60 | jq '.Forward.Dt = 1e-9' | %s -f" S_RESET"\n",
           exename, exename, exename, exename, exename, exename, exename, exename, exename, exename, exename, exename, exename);
}
