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
\file    mcx_shapes.cpp
@brief   3D shape parsing and rasterization unit

In this unit, we load and parse a JSON-formatted shape file,
rasterize the 3D objects and subsequently add to a voxelated volume.
The JSON text is parsed by jdai (https://github.com/NeuroJSON/jdai).
*******************************************************************************/

#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>
#include <vector>
#include "mcx_jdata.hpp"
#include "mcx_shapes.h"

#define MIN(a,b)           ((a)<(b)?(a):(b))
#define MAX(a,b)           ((a)>(b)?(a):(b))

using mcxj::jdata;

typedef int (*ShapeRasterizer)(const jdata* obj, const char* name, Grid3D* g);

static int mcx_raster_origin(const jdata* obj, const char* name, Grid3D* g);
static int mcx_raster_grid(const jdata* obj, const char* name, Grid3D* g);
static int mcx_raster_subgrid(const jdata* obj, const char* name, Grid3D* g);
static int mcx_raster_sphere(const jdata* obj, const char* name, Grid3D* g);
static int mcx_raster_box(const jdata* obj, const char* name, Grid3D* g);
static int mcx_raster_slabs(const jdata* obj, const char* name, Grid3D* g);
static int mcx_raster_layers(const jdata* obj, const char* name, Grid3D* g);
static int mcx_raster_cylinder(const jdata* obj, const char* name, Grid3D* g);
static int mcx_raster_upperspace(const jdata* obj, const char* name, Grid3D* g);

const char* ShapeTags[] = {"Name", "Origin", "Grid", "Subgrid", "Sphere", "Box", "XSlabs",
                           "YSlabs", "ZSlabs", "XLayers", "YLayers", "ZLayers",
                           "Cylinder", "UpperSpace", NULL
                          };
static const ShapeRasterizer Rasterizers[] = {NULL, mcx_raster_origin, mcx_raster_grid, mcx_raster_subgrid,
                                              mcx_raster_sphere, mcx_raster_box, mcx_raster_slabs, mcx_raster_slabs,
                                              mcx_raster_slabs, mcx_raster_layers, mcx_raster_layers,
                                              mcx_raster_layers, mcx_raster_cylinder, mcx_raster_upperspace, NULL
                                             };
char ErrorMsg[MAX_SHAPE_ERR] = {'\0'};

/** the index of voxel (i,j,k) in the volume */
static inline size_t mcx_voxel(const Grid3D* g, int i, int j, int k) {
    return g->rowmajor ? ((size_t)i * g->dim->y + j) * g->dim->z + k : ((size_t)k * g->dim->y + j) * g->dim->x + i;
}

/** the n numbers of a list of exactly n elements */
static bool mcx_getvec(const jdata* val, size_t n, float* out) {
    if (!mcxj::isarray(val) || mcxj::len(val) != n) {
        return false;
    }

    for (size_t i = 0; i < n; i++) {
        out[i] = (float)mcxj::at(val, i);
    }

    return true;
}

/** the "Tag" of a shape (0 if absent) */
static int mcx_shapetag(const jdata* obj) {
    return mcxj::inum(mcxj::find(obj, "Tag"));
}

/** the axis of an X/Y/Z-Slabs or -Layers command, -1 if none */
static int mcx_shapeaxis(const char* name) {
    return (name[0] >= 'X' && name[0] <= 'Z') ? name[0] - 'X' : -1;
}

/*******************************************************************************/
int mcx_load_jsonshapes(Grid3D* g, char* fname) {
    FILE* fp = fopen(fname, "rb");

    if (fp == NULL) {
        sprintf(ErrorMsg, "Can not read the JSON file");
        return -2;
    }

    if (g == NULL) {
        fclose(fp);
        sprintf(ErrorMsg, "The background grid is not initialized");
        return -3;
    }

    if (strstr(fname, ".json") != NULL) {
        std::string jbuf;
        char chunk[65536];
        size_t n;

        while ((n = fread(chunk, 1, sizeof(chunk), fp)) > 0) {
            jbuf.append(chunk, n);
        }

        fclose(fp);

        if (jbuf.empty()) {
            snprintf(ErrorMsg, MAX_SHAPE_ERR, "Failed when reading a JSON file from %s", fname);
            return -1;
        }

        return mcx_parse_shapestring(g, &jbuf[0]);
    }

    fclose(fp);
    return 0;
}

/*******************************************************************************/
/*! \fn int mcx_parse_shapestring(Grid3D *g, char *shapedata)

    \brief Load JSON-formatted shape definitions from a string
    \param g A structure pointing to the volume and dimension data
    \param shapedata A string containg the JSON shape data
*/

int mcx_parse_shapestring(Grid3D* g, char* shapedata) {
    if (g && shapedata) {
        jdata jroot;
        std::string fixed;

        if (mcxj::lenient(shapedata, fixed)) {
            shapedata = &fixed[0];
        }

        /* the plain JSON reader (no JData decoding): mcxlab and pmcx link nothing else of jdai */
        try {
            jroot = jdai::parse_json(shapedata, strlen(shapedata));
        } catch (const jdai::Error& e) {
            /* print the 50 characters before the error and the 50 after it */
            size_t len = strlen(shapedata), pos = MIN(e.pos(), len);
            size_t from = (pos >= 50) ? pos - 50 : 0;

            if (e.pos() < len) {
                fprintf(stderr, "%.*s<error>%.50s\n", (int)(pos - from), shapedata + from, shapedata + pos);
            }

            sprintf(ErrorMsg, "Invalid JSON file");
            return -2;
        } catch (const std::exception& e) {
            snprintf(ErrorMsg, MAX_SHAPE_ERR, "Invalid JSON file: %s", e.what());
            return -2;
        }

        return mcx_parse_jsonshapes(jroot, g);
    }

    return 0;
}

/*******************************************************************************/
/*! \fn int mcx_parse_jsonshapes(const jdai::Value& root, Grid3D *g)

    \brief Parse a JSON-formatted shape file and rasterize the objects to the volume
    \param root the root object of the shape block, which holds a "Shapes" list
    \param g  A structure pointing to the volume and dimension data
*/

int mcx_parse_jsonshapes(const jdai::Value& root, Grid3D* g) {
    int objcount = 1;

    if (g && g->dim && g->dim->x * g->dim->y * g->dim->z > 0) {
        size_t n = (size_t)g->dim->x * g->dim->y * g->dim->z;

        if (g->vol && *(g->vol)) {
            (*(g->vol)) = (unsigned int*)realloc((void*)(*(g->vol)), sizeof(unsigned int) * n);
        } else {
            (*(g->vol)) = (unsigned int*)calloc(sizeof(unsigned int), n);
        }
    }

    const jdata* shapes = mcxj::find(&root, "Shapes");

    if (shapes == NULL || !shapes->is_array()) {
        return 0;
    }

    /* each element is an object of one shape, {"Sphere": {...}}; its first member names it */
    for (size_t s = 0; s < shapes->size(); s++, objcount++) {
        const jdata& el = (*shapes)[s];

        if (!el.is_object() || el.size() == 0) {
            break;
        }

        const std::string& name = el.members().front().first;
        const jdata& body = el.members().front().second;
        int id = mcx_find_shapeid((char*)name.c_str());
        ShapeRasterizer raster = NULL;

        if (id >= 0 && id < (int)(sizeof(ShapeTags) / sizeof(char*))) {
            raster = Rasterizers[id];
        } else {
            snprintf(ErrorMsg, MAX_SHAPE_ERR, "The #%d element in the Shapes section has an undefined tag %s",
                     objcount, name.c_str());
            return -(objcount + 100);
        }

        if (raster) {
            id = raster(&body, name.c_str(), g);

            if (id) {
                return id;
            }
        }
    }

    return 0;
}

/*******************************************************************************/
/*! \brief Reset the origin of the domain, default is [0,0,0] */

static int mcx_raster_origin(const jdata* obj, const char*, Grid3D* g) {
    float o[3];

    if (mcx_getvec(obj, 3, o)) {
        g->orig.x = o[0];
        g->orig.y = o[1];
        g->orig.z = o[2];
    } else {
        sprintf(ErrorMsg, "An Origin record does not contain a triplet");
        return 1;
    }

    return 0;
}

/*******************************************************************************/
/*! \brief Rasterize a 3D sphere and add to the volume */

static int mcx_raster_sphere(const jdata* obj, const char*, Grid3D* g) {
    float O[3], R, R2, dx, dy, dz;
    int i, j, k, tag;

    if (!mcx_getvec(mcxj::find(obj, "O"), 3, O)) {
        sprintf(ErrorMsg, "A Sphere command misses O field");
        return 1;
    }

    const jdata* val = mcxj::find(obj, "R");

    if (val) {
        R = mcxj::num(val);
    } else {
        sprintf(ErrorMsg, "A Sphere command misses R field");
        return 2;
    }

    tag = mcx_shapetag(obj);
    R2 = R * R;

    for (k = 0; k < (int)g->dim->z; k++) {
        dz = (k + 0.5f) - O[2];

        for (j = 0; j < (int)g->dim->y; j++) {
            dy = (j + 0.5f) - O[1];

            for (i = 0; i < (int)g->dim->x; i++) {
                dx = (i + 0.5f) - O[0];

                if (dx * dx + dy * dy + dz * dz <= R2) {
                    (*(g->vol))[mcx_voxel(g, i, j, k)] = tag;
                }
            }
        }
    }

    return 0;
}

/*******************************************************************************/
/*! \brief Rasterize a 3D rectangular region (integer, 1-based corner) and add to the volume */

static int mcx_raster_subgrid(const jdata* obj, const char*, Grid3D* g) {
    int O[3] = {0}, S[3] = {0};
    int i, j, k, tag;
    const jdata* val = mcxj::find(obj, "O");

    if (mcxj::isarray(val) && mcxj::len(val) == 3) {
        O[0] = mcxj::iat(val, 0) - 1 - g->orig.x; /*Subgrid: numbers start from 1*/
        O[1] = mcxj::iat(val, 1) - 1 - g->orig.y;
        O[2] = mcxj::iat(val, 2) - 1 - g->orig.z;
    } else {
        sprintf(ErrorMsg, "A Subgrid command misses O field");
        return 1;
    }

    val = mcxj::find(obj, "Size");

    if (mcxj::isarray(val) && mcxj::len(val) == 3) {
        S[0] = mcxj::iat(val, 0);
        S[1] = mcxj::iat(val, 1);
        S[2] = mcxj::iat(val, 2);
    } else {
        sprintf(ErrorMsg, "A Box command misses Size field");
        return 2;
    }

    tag = mcx_shapetag(obj);

    for (k = 0; k < (int)g->dim->z; k++) {
        if (k < O[2] || k > O[2] + S[2]) {
            continue;
        }

        for (j = 0; j < (int)g->dim->y; j++) {
            if (j < O[1] || j > O[1] + S[1]) {
                continue;
            }

            for (i = 0; i < (int)g->dim->x; i++) {
                if (i < O[0] || i > O[0] + S[0]) {
                    continue;
                }

                (*(g->vol))[mcx_voxel(g, i, j, k)] = tag;
            }
        }
    }

    return 0;
}

/*******************************************************************************/
/*! \brief Rasterize a 3D rectangular region and add to the volume */

static int mcx_raster_box(const jdata* obj, const char*, Grid3D* g) {
    float O[3] = {0.f}, S[3] = {0.f}, dx, dy, dz;
    int i, j, k, tag;

    if (mcx_getvec(mcxj::find(obj, "O"), 3, O)) {
        O[0] -= g->orig.x;
        O[1] -= g->orig.y;
        O[2] -= g->orig.z;
    } else {
        sprintf(ErrorMsg, "A Box command misses O field");
        return 1;
    }

    if (!mcx_getvec(mcxj::find(obj, "Size"), 3, S)) {
        sprintf(ErrorMsg, "A Box command misses Size field");
        return 2;
    }

    tag = mcx_shapetag(obj);

    for (k = 0; k < (int)g->dim->z; k++) {
        dz = (k + 0.5f);

        if (dz < O[2] || dz > O[2] + S[2]) {
            continue;
        }

        for (j = 0; j < (int)g->dim->y; j++) {
            dy = (j + 0.5f);

            if (dy < O[1] || dy > O[1] + S[1]) {
                continue;
            }

            for (i = 0; i < (int)g->dim->x; i++) {
                dx = (i + 0.5f);

                if (dx < O[0] || dx > O[0] + S[0]) {
                    continue;
                }

                (*(g->vol))[mcx_voxel(g, i, j, k)] = tag;
            }
        }
    }

    return 0;
}

/*******************************************************************************/
/*! \brief Rasterize a finite 3D cylindrical region and add to the volume */

static int mcx_raster_cylinder(const jdata* obj, const char*, Grid3D* g) {
    float C0[3], C1[3], v[3], d0, R, R2, d, dx, dy, dz;
    int i, j, k, tag;

    if (mcx_getvec(mcxj::find(obj, "C0"), 3, C0)) {
        C0[0] -= g->orig.x;
        C0[1] -= g->orig.y;
        C0[2] -= g->orig.z;
    } else {
        sprintf(ErrorMsg, "A Cylinder command misses C0 field");
        return 1;
    }

    if (mcx_getvec(mcxj::find(obj, "C1"), 3, C1)) {
        C1[0] -= g->orig.x;
        C1[1] -= g->orig.y;
        C1[2] -= g->orig.z;
    } else {
        sprintf(ErrorMsg, "A Cylinder command misses C1 field");
        return 1;
    }

    v[0] = C1[0] - C0[0];
    v[1] = C1[1] - C0[1];
    v[2] = C1[2] - C0[2];
    d0 = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);

    if (d0 == 0.f) {
        sprintf(ErrorMsg, "Coincident end points in the definition of Cylinder command");
        return 1;
    }

    v[0] /= d0;
    v[1] /= d0;
    v[2] /= d0;

    const jdata* val = mcxj::find(obj, "R");

    if (val) {
        R = mcxj::num(val);
    } else {
        sprintf(ErrorMsg, "A Sphere command misses R field");
        return 2;
    }

    tag = mcx_shapetag(obj);
    R2 = R * R;

    for (k = 0; k < (int)g->dim->z; k++) {
        dz = (k + 0.5f) - C0[2];

        for (j = 0; j < (int)g->dim->y; j++) {
            dy = (j + 0.5f) - C0[1];

            for (i = 0; i < (int)g->dim->x; i++) {
                dx = (i + 0.5f) - C0[0];
                d = v[0] * dx + v[1] * dy + v[2] * dz; /* (|PC0|*cos(theta)) */

                if (d > d0 || d < 0.f) {
                    continue;
                }

                d = dx * dx + dy * dy + dz * dz - d * d; /* (|PC0|*sin(theta))^2 */

                if (d <= R2) {
                    (*(g->vol))[mcx_voxel(g, i, j, k)] = tag;
                }
            }
        }
    }

    return 0;
}

/*******************************************************************************/
/*! \brief Rasterize a 3D layered-slab structure and add to the volume

    "Bound" is one [start, end] pair, or a list of them, along the axis
*/

static int mcx_raster_slabs(const jdata* obj, const char* name, Grid3D* g) {
    int i, j, k, tag, num = 0, dir = mcx_shapeaxis(name), p;

    if (dir < 0 || strcmp(name + 1, "Slabs")) {
        sprintf(ErrorMsg, "Unsupported layer command");
        return 1;
    }

    const jdata* val = mcxj::find(obj, "Bound");

    if (val == NULL || !val->is_array()) {
        snprintf(ErrorMsg, MAX_SHAPE_ERR, "A %s command misses Bound field or not an array", name);
        return 1;
    }

    num = (int)val->size();

    if (num == 0) {
        return 0;
    }

    bool single = (num == 2 && !(*val)[0].is_array());

    if (single) {
        num = 1;
    }

    /* one pair of bounds per slab (it used to be sized by the members of the command) */
    std::vector<float> bd(2 * num);

    for (i = 0; i < num; i++) {
        const jdata* pair = single ? val : &(*val)[i];

        if (!mcxj::isarray(pair) || mcxj::len(pair) != 2) {
            sprintf(ErrorMsg, "The Bound field must contain number pairs");
            return 2;
        }

        bd[i << 1]       = MAX(mcxj::at(pair, 0) - 0.5, 0.0); /*inclusive of both ends*/
        bd[(i << 1) + 1] = MIN(mcxj::at(pair, 1), (double)(&(g->dim->x))[dir]);

        if (bd[(i << 1) + 1] < bd[i << 1]) {
            float tmp = bd[(i << 1) + 1];
            bd[(i << 1) + 1] = bd[i << 1];
            bd[i << 1] = tmp;
        }
    }

    tag = mcx_shapetag(obj);

    for (p = 0; p < (num << 1); p += 2) {
        int lo[3] = {0, 0, 0}, hi[3] = {(int)g->dim->x, (int)g->dim->y, (int)g->dim->z};
        lo[dir] = (int)bd[p];
        hi[dir] = (int)bd[p + 1];

        for (k = lo[2]; k < hi[2]; k++)
            for (j = lo[1]; j < hi[1]; j++)
                for (i = lo[0]; i < hi[0]; i++) {
                    (*(g->vol))[mcx_voxel(g, i, j, k)] = tag;
                }
    }

    return 0;
}

/*******************************************************************************/
/*! \brief Rasterize a 3D layer structure and add to the volume

    the command is one [start, end, tag] triplet, or a list of them, 1-based along the axis
*/

static int mcx_raster_layers(const jdata* obj, const char* name, Grid3D* g) {
    int i, j, k, num = 0, dir = mcx_shapeaxis(name), p;

    if (dir < 0 || strcmp(name + 1, "Layers")) {
        snprintf(ErrorMsg, MAX_SHAPE_ERR, "Unsupported command %s", name);
        return 1;
    }

    if (obj == NULL || !obj->is_array()) {
        snprintf(ErrorMsg, MAX_SHAPE_ERR, "A %s object must be an array", name);
        return 1;
    }

    num = (int)obj->size();

    if (num == 0) {
        return 0;
    }

    bool single = (num == 3 && !(*obj)[0].is_array());

    if (single) {
        num = 1;
    }

    std::vector<int> bd(3 * num);

    for (i = 0; i < num; i++) {
        const jdata* item = single ? obj : &(*obj)[i];

        if (!mcxj::isarray(item) || mcxj::len(item) != 3) {
            snprintf(ErrorMsg, MAX_SHAPE_ERR, "The %s must contain integer triplets", name);
            return 2;
        }

        bd[i * 3]     = MAX(mcxj::iat(item, 0), 1) - 1; /*inclusive of both ends*/
        bd[i * 3 + 1] = MIN(mcxj::iat(item, 1), (int)(&(g->dim->x))[dir]);
        bd[i * 3 + 2] = mcxj::iat(item, 2);

        if (bd[i * 3 + 1] < bd[i * 3]) {
            int tmp = bd[i * 3 + 1];
            bd[i * 3 + 1] = bd[i * 3];
            bd[i * 3] = tmp;
        }
    }

    for (p = 0; p < num * 3; p += 3) {
        int lo[3] = {0, 0, 0}, hi[3] = {(int)g->dim->x, (int)g->dim->y, (int)g->dim->z};
        lo[dir] = bd[p];
        hi[dir] = bd[p + 1];

        for (k = lo[2]; k < hi[2]; k++)
            for (j = lo[1]; j < hi[1]; j++)
                for (i = lo[0]; i < hi[0]; i++) {
                    (*(g->vol))[mcx_voxel(g, i, j, k)] = bd[p + 2];
                }
    }

    return 0;
}

/*******************************************************************************/
/*! \brief Rasterize a 3D semi-space region, C[0]*x+C[1]*y+C[2]*z > C[3], and add to the volume */

static int mcx_raster_upperspace(const jdata* obj, const char*, Grid3D* g) {
    float C[4], dx, dy, dz;
    int i, j, k, tag;

    if (!mcx_getvec(mcxj::find(obj, "Coef"), 4, C)) {
        sprintf(ErrorMsg, "An UpperSpace command misses Coef field");
        return 1;
    }

    tag = mcx_shapetag(obj);

    for (k = 0; k < (int)g->dim->z; k++) {
        dz = (k + 0.5f);

        for (j = 0; j < (int)g->dim->y; j++) {
            dy = (j + 0.5f);

            for (i = 0; i < (int)g->dim->x; i++) {
                dx = (i + 0.5f);

                if (C[0]*dx + C[1]*dy + C[2]*dz > C[3]) {
                    (*(g->vol))[mcx_voxel(g, i, j, k)] = tag;
                }
            }
        }
    }

    return 0;
}

/*******************************************************************************/
/*! \brief Recreate the background grid with a different dimension or medium */

static int mcx_raster_grid(const jdata* obj, const char*, Grid3D* g) {
    size_t dimxyz = 0;
    const jdata* val = mcxj::find(obj, "Size");

    if (mcxj::isarray(val) && mcxj::len(val) == 3) {
        g->dim->x = (unsigned int)mcxj::at(val, 0);
        g->dim->y = (unsigned int)mcxj::at(val, 1);
        g->dim->z = (unsigned int)mcxj::at(val, 2);
        dimxyz = (size_t)g->dim->x * g->dim->y * g->dim->z;

        if (dimxyz > 0) {
            if (g->vol && *g->vol) {
                free(*(g->vol));
            }

            *(g->vol) = (unsigned int*)calloc(dimxyz, sizeof(int));
        } else {
            *(g->vol) = NULL;
        }
    } else {
        sprintf(ErrorMsg, "A Grid command misses Size field");
        return 1;
    }

    if (mcxj::find(obj, "Tag")) {
        unsigned int tag = mcx_shapetag(obj);

        if (g->vol && *(g->vol))
            for (size_t i = 0; i < dimxyz; i++) {
                (*(g->vol))[i] = tag;
            }
    }

    return 0;
}

/*******************************************************************************/
/*! \fn int mcx_find_shapeid(char *shapename)

    \brief Look up the JSON object tag and return the index to the processing function
    \param shapename The string of the JSON shape object
*/

int mcx_find_shapeid(char* shapename) {
    int i = 0;

    while (ShapeTags[i]) {
        if (strcmp(shapename, ShapeTags[i]) == 0) {
            return i;
        }

        i++;
    }

    return -1;
}

/*******************************************************************************/
/*! \fn char * mcx_last_shapeerror()

    \brief return the last error message encountered in the processing
*/

char* mcx_last_shapeerror(void) {
    return ErrorMsg;
}
