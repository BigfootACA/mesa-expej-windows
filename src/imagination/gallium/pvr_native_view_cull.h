/* SPDX-License-Identifier: MIT */
/* Copyright (c) 2026 Shawn Chain */
#ifndef PVR_NATIVE_VIEW_CULL_H
#define PVR_NATIVE_VIEW_CULL_H

#if (defined(__aarch64__) || defined(__arm64ec__)) && defined(__ARM_NEON)
#include <arm_neon.h>
#define NATIVE_CULL_NEON 1
#else
#define NATIVE_CULL_NEON 0
#endif

enum { native_cull_min_verts = 32768 };

struct native_cull_view {
   float matrix[4][4], scale[2];
   double sc[4];
   double g_scale_cap, g_base_cap, pad_per_N;
   uint64_t serial;
   unsigned kept, first_kept;
   bool positive, halfz, bounded;
   uint16_t *indices;
};

/* Padded so that one vector load reads a whole entry. */
struct native_projected_position {
   float x, y;
   unsigned clip, pad;
};

enum { native_projection_block = 64, native_cull_cluster_tris = 32 };
struct native_projection_bounds {
   float lo[3], hi[3];
};

/* 64-byte single cache-line AoSoA-4 triangle planes. */
struct native_plane4 {
   float nx[4], ny[4], nz[4], d[4];
};

enum {
   NATIVE_CULL_PLANE_VALID = 1u << 0,
   NATIVE_CULL_CONE_VALID  = 1u << 1,
   NATIVE_CULL_UNIT_VALID  = 1u << 2,
   NATIVE_CULL_UNIFORM_L   = 1u << 3,
};

/* Hot 64-byte single cache-line cluster cone record (read in mesh_all_inside). */
struct native_cull_cone {
   float center[3];
   float n_lo[3];
   float n_hi[3];
   float d_lo, d_hi;
   float inv_min_N;
   float max_N;
   float max_L_over_N;
   float max_L;
   uint16_t tri_count;
   uint8_t flags;
   uint8_t pad;
};
static_assert(sizeof(struct native_cull_cone) == 64,
              "native_cull_cone must fit in one 64-byte cache line");

/* Cold per-cluster AABB (only touched when !mesh_all_inside). */
struct native_cull_box {
   float pos_lo[3], pos_hi[3];
};

struct native_cull_mesh {
   unsigned offset, next_view, first_count, points;
   unsigned num_clusters, first_clusters, total_tris;
   size_t index_offset;
   uint64_t window_serial;
   uint64_t derived_id;
   uint32_t derived_ubo_vals[NATIVE_POS_MAX_UBOS];
   uint8_t derived_ubo_count;
   float extent[3];
   float pos_lo[3], pos_hi[3];
   double pos_center[3], pos_radius;
   bool all_planes_valid, allow_reorder;
   struct native_projection_bounds *bounds;
   struct native_cull_cone *cones;
   struct native_plane4 *planes;
   struct native_cull_box *cluster_boxes;
   float *tri_L;
   float (*position)[3];
   struct native_projected_position *window;
   uint8_t *point_uncertain;
   void *corners;
   uint16_t *indices;
   struct native_cull_view views[2];
};

/* GPU-side locality can duplicate whole vertices. The software projection
 * needs only unique XYZ positions and a mapping for each triangle corner.
 * Keep that mapping separate from the original 16-bit hardware indices. */
static ATTRIBUTE_NOINLINE struct native_cull_mesh *
native_cull_mesh_create(const struct native_vertex_cache *cache, unsigned offset,
                        size_t index_offset, bool allow_reorder,
                        const struct native_derived_clip_transform *dt,
                        const uint32_t *ubo_words, unsigned ubo_dwords)
{
   if (dt) {
      for (unsigned i = 0; i < dt->prog.num_ubos; i++)
         if (dt->prog.ubo_words[i] >= ubo_dwords)
            return NULL;
   }
   const unsigned count = cache->vertices, vertices = cache->unique;
   unsigned stride = cache->output[0].stride;
   size_t bytes = (size_t)count * sizeof(uint16_t);
   if (count % 3 || offset + 12 > stride || (uint64_t)vertices * stride > cache->index_offset ||
       index_offset + bytes > cache->bo.size || vertices > count)
      return NULL;
   const unsigned total_tris = count / 3;
   const bool is_spatial = cache->spatial_index_offset && index_offset == cache->spatial_index_offset;
   const unsigned first_count = !is_spatial && cache->split.first_count ? cache->split.first_count : count;
   const unsigned first_aligned = first_count % 3 ? count : MIN2(first_count, count);
   const unsigned first_tris = first_aligned / 3;
   const unsigned first_clusters = DIV_ROUND_UP(first_tris, native_cull_cluster_tris);
   const unsigned num_clusters = first_clusters + DIV_ROUND_UP(total_tris - first_tris, native_cull_cluster_tris);
   const size_t tri_stride = align(total_tris, 4);
   const size_t plane_groups = tri_stride / 4;
   size_t entries = util_next_power_of_two(2 * vertices);
   size_t blocks = DIV_ROUND_UP(vertices, native_projection_block);
   size_t corner_bytes = vertices <= UINT16_MAX + 1u ? 2 : 4;
   size_t unc_bytes = dt ? align((size_t)vertices, 8) : 0;
   size_t alloc_bytes = sizeof(struct native_cull_mesh) +
      blocks * sizeof(struct native_projection_bounds) +
      (size_t)num_clusters * (sizeof(struct native_cull_cone) + sizeof(struct native_cull_box)) +
      plane_groups * sizeof(struct native_plane4) +
      tri_stride * sizeof(float) +
      (size_t)vertices * (3 * sizeof(float) + sizeof(struct native_projected_position)) +
      unc_bytes +
      (size_t)count * corner_bytes + 3 * bytes + 192;
   struct native_cull_mesh *mesh = calloc(1, alloc_bytes);
   uint32_t *table = calloc(entries + vertices, sizeof(*table));
   struct native_position_box *point_boxes = dt ? malloc((size_t)vertices * sizeof(*point_boxes)) : NULL;
   if (!mesh || !table || (dt && !point_boxes)) {
      free(mesh);
      free(table);
      free(point_boxes);
      return NULL;
   }

   mesh->offset = offset;
   mesh->index_offset = index_offset;
   mesh->first_count = first_count;
   mesh->total_tris = total_tris;
   mesh->first_clusters = first_clusters;
   mesh->num_clusters = num_clusters;
   mesh->allow_reorder = allow_reorder;
   if (dt) {
      mesh->derived_id = dt->id;
      mesh->derived_ubo_count = dt->prog.num_ubos;
      for (unsigned i = 0; i < dt->prog.num_ubos; i++)
         mesh->derived_ubo_vals[i] = ubo_words[dt->prog.ubo_words[i]];
   }
   mesh->bounds = (struct native_projection_bounds *)(mesh + 1);
   mesh->cones = (struct native_cull_cone *)ALIGN_POT((uintptr_t)(mesh->bounds + blocks), 64);
   mesh->planes = (struct native_plane4 *)(mesh->cones + num_clusters);
   mesh->cluster_boxes = (struct native_cull_box *)(mesh->planes + plane_groups);
   mesh->tri_L = (float *)(mesh->cluster_boxes + num_clusters);
   mesh->position = (float (*)[3])(mesh->tri_L + tri_stride);
   mesh->window = (struct native_projected_position *)(mesh->position + vertices);
   if (dt) {
      mesh->point_uncertain = (uint8_t *)(mesh->window + vertices);
      mesh->corners = mesh->point_uncertain + unc_bytes;
   } else {
      mesh->corners = mesh->window + vertices;
   }
   uint32_t *point_id = table + entries;
   const uint8_t *packed = cache->bo.map;
   for (unsigned i = 0; i < vertices; i++) {
      float raw_xyz[3], xyz[3];
      memcpy(raw_xyz, packed + (size_t)i * stride + offset, sizeof(raw_xyz));
      bool uncertain = false;
      float plo[3], phi[3];
      if (dt) {
         for (unsigned k = 0; k < 3; k++) {
            if (!(fabsf(raw_xyz[k]) < 1e12f))
               goto fail;
         }
         if (!native_pos_eval(&dt->prog, ubo_words, raw_xyz, xyz, &uncertain))
            goto fail;
         if (uncertain) {
            if (!native_pos_eval_interval(&dt->prog, ubo_words, raw_xyz, plo, phi))
               goto fail;
         } else {
            memcpy(plo, xyz, sizeof(plo));
            memcpy(phi, xyz, sizeof(phi));
         }
      } else {
         memcpy(xyz, raw_xyz, sizeof(xyz));
      }
      unsigned slot = _mesa_hash_data(xyz, sizeof(xyz)) & (entries - 1);
      while (table[slot] && memcmp(xyz, mesh->position[table[slot] - 1], sizeof(xyz)))
         slot = (slot + 1) & (entries - 1);
      if (!table[slot]) {
         unsigned pid = mesh->points;
         struct native_projection_bounds *b = mesh->bounds + pid / native_projection_block;
         for (unsigned k = 0; k < 3; k++) {
            if (!(fabsf(xyz[k]) < 1e12f))
               goto fail;
            float lo_k = dt ? plo[k] : xyz[k];
            float hi_k = dt ? phi[k] : xyz[k];
            mesh->extent[k] = MAX2(mesh->extent[k], MAX2(fabsf(lo_k), fabsf(hi_k)));
            if (!(pid % native_projection_block)) {
               b->lo[k] = lo_k;
               b->hi[k] = hi_k;
            } else {
               b->lo[k] = MIN2(b->lo[k], lo_k);
               b->hi[k] = MAX2(b->hi[k], hi_k);
            }
            if (dt) {
               point_boxes[pid].lo[k] = lo_k;
               point_boxes[pid].hi[k] = hi_k;
            }
         }
         memcpy(mesh->position[pid], xyz, sizeof(xyz));
         if (mesh->point_uncertain)
            mesh->point_uncertain[pid] = uncertain ? 1 : 0;
         table[slot] = ++mesh->points;
      } else if (dt && uncertain) {
         unsigned pid = table[slot] - 1;
         mesh->point_uncertain[pid] = 1;
         struct native_projection_bounds *b = mesh->bounds + pid / native_projection_block;
         for (unsigned k = 0; k < 3; k++) {
            point_boxes[pid].lo[k] = MIN2(point_boxes[pid].lo[k], plo[k]);
            point_boxes[pid].hi[k] = MAX2(point_boxes[pid].hi[k], phi[k]);
            b->lo[k] = MIN2(b->lo[k], plo[k]);
            b->hi[k] = MAX2(b->hi[k], phi[k]);
            mesh->extent[k] = MAX2(mesh->extent[k], MAX2(fabsf(plo[k]), fabsf(phi[k])));
         }
      }
      point_id[i] = table[slot] - 1;
   }
   bool narrow = mesh->points <= UINT16_MAX + 1u;
   mesh->indices = (uint16_t *)((uint8_t *)mesh->corners + (narrow ? 2u : 4u) * count);
   for (unsigned k = 0; k < ARRAY_SIZE(mesh->views); k++)
      mesh->views[k].indices = mesh->indices + (1 + k) * count;
   memcpy(mesh->indices, packed + index_offset, bytes);
   for (unsigned i = 0; i < count; i++) {
      unsigned id = (i < mesh->first_count ? 0 : cache->split.second_base) + mesh->indices[i];
      if (id >= vertices)
         goto fail;
      if (narrow)
         ((uint16_t *)mesh->corners)[i] = point_id[id];
      else
         ((uint32_t *)mesh->corners)[i] = point_id[id];
   }
   /* For order-independent opaque depth-tested meshes, group triangles within
    * each split part by (4x4x4 spatial Morton, 8x8 octahedral normal Morton,
    * 4x4x4 fine Morton) so each 32-tri cluster preserves vertex-cache spatial
    * locality alongside tight normal cones, winding, and split bases. */
   if (allow_reorder && total_tris >= 256 && mesh->points > 0) {
      float glo[3] = {FLT_MAX, FLT_MAX, FLT_MAX};
      float ghi[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
      for (unsigned i = 0; i < mesh->points; i++) {
         for (unsigned k = 0; k < 3; k++) {
            glo[k] = MIN2(glo[k], mesh->position[i][k]);
            ghi[k] = MAX2(ghi[k], mesh->position[i][k]);
         }
      }
      double scale[3];
      for (unsigned k = 0; k < 3; k++) {
         double ext = (double)ghi[k] - (double)glo[k];
         scale[k] = ext > 0.0 ? 15.999 / ext : 0.0;
      }
      unsigned max_part = MAX2(first_tris, total_tris - first_tris);
      size_t max_idx_bytes = (size_t)max_part * 3 * sizeof(uint16_t);
      size_t max_cor_bytes = (size_t)max_part * 3 * (narrow ? 2u : 4u);
      uint32_t *keys = malloc((size_t)max_part * sizeof(*keys));
      uint32_t *ord_a = malloc((size_t)max_part * sizeof(*ord_a));
      uint32_t *ord_b = malloc((size_t)max_part * sizeof(*ord_b));
      uint16_t *tmp_idx = malloc(max_idx_bytes);
      void *tmp_cor = malloc(max_cor_bytes);
      if (keys && ord_a && ord_b && tmp_idx && tmp_cor) {
         static const uint16_t exp3_4[16] = {
            0x000, 0x001, 0x008, 0x009, 0x040, 0x041, 0x048, 0x049,
            0x200, 0x201, 0x208, 0x209, 0x240, 0x241, 0x248, 0x249,
         };
         static const uint8_t exp2_3[8] = {0, 1, 4, 5, 16, 17, 20, 21};
         for (unsigned part = 0; part < 2; part++) {
            unsigned p_begin = part == 0 ? 0 : first_tris;
            unsigned p_end = part == 0 ? first_tris : total_tris;
            unsigned ntris = p_end - p_begin;
            if (ntris < 256)
               continue;
            uint16_t *p_idx = mesh->indices + p_begin * 3;
            const uint16_t *nc = (const uint16_t *)mesh->corners + p_begin * 3;
            const uint32_t *wc = (const uint32_t *)mesh->corners + p_begin * 3;
            for (unsigned t = 0; t < ntris; t++) {
               unsigned i0 = narrow ? nc[3 * t + 0] : wc[3 * t + 0];
               unsigned i1 = narrow ? nc[3 * t + 1] : wc[3 * t + 1];
               unsigned i2 = narrow ? nc[3 * t + 2] : wc[3 * t + 2];
               const float *p0 = mesh->position[i0];
               const float *p1 = mesh->position[i1];
               const float *p2 = mesh->position[i2];
               unsigned q[3];
               for (unsigned k = 0; k < 3; k++) {
                  double c = ((double)p0[k] + (double)p1[k] + (double)p2[k]) * (1.0 / 3.0);
                  int qi = (int)((c - (double)glo[k]) * scale[k]);
                  q[k] = (unsigned)CLAMP(qi, 0, 15);
               }
               uint32_t m12 = (uint32_t)exp3_4[q[0]] |
                              ((uint32_t)exp3_4[q[1]] << 1) |
                              ((uint32_t)exp3_4[q[2]] << 2);
               uint32_t coarse6 = (m12 >> 6) & 0x3fu;
               uint32_t fine6 = m12 & 0x3fu;
               double e1x = (double)p1[0] - p0[0], e1y = (double)p1[1] - p0[1], e1z = (double)p1[2] - p0[2];
               double e2x = (double)p2[0] - p0[0], e2y = (double)p2[1] - p0[1], e2z = (double)p2[2] - p0[2];
               double fnx = e1y * e2z - e1z * e2y;
               double fny = e1z * e2x - e1x * e2z;
               double fnz = e1x * e2y - e1y * e2x;
               double l1 = fabs(fnx) + fabs(fny) + fabs(fnz);
               uint32_t oct6 = 0;
               if (l1 > 1e-30 && isfinite(l1)) {
                  double ox = fnx / l1, oy = fny / l1;
                  if (fnz < 0.0) {
                     double tx = (1.0 - fabs(oy)) * (ox >= 0.0 ? 1.0 : -1.0);
                     double ty = (1.0 - fabs(ox)) * (oy >= 0.0 ? 1.0 : -1.0);
                     ox = tx;
                     oy = ty;
                  }
                  unsigned nu = (unsigned)CLAMP((int)((ox * 0.5 + 0.5) * 8.0), 0, 7);
                  unsigned nv = (unsigned)CLAMP((int)((oy * 0.5 + 0.5) * 8.0), 0, 7);
                  oct6 = (uint32_t)exp2_3[nu] | ((uint32_t)exp2_3[nv] << 1);
               }
               keys[t] = (coarse6 << 12) | (oct6 << 6) | fine6;
               ord_a[t] = t;
            }
            for (unsigned shift = 0; shift < 18; shift += 9) {
               uint32_t hist[512] = {0};
               for (unsigned t = 0; t < ntris; t++)
                  hist[(keys[ord_a[t]] >> shift) & 0x1ffu]++;
               uint32_t sum = 0;
               for (unsigned b = 0; b < 512; b++) {
                  uint32_t c = hist[b];
                  hist[b] = sum;
                  sum += c;
               }
               for (unsigned t = 0; t < ntris; t++) {
                  uint32_t id = ord_a[t];
                  ord_b[hist[(keys[id] >> shift) & 0x1ffu]++] = id;
               }
               uint32_t *tmp = ord_a;
               ord_a = ord_b;
               ord_b = tmp;
            }
            if (narrow) {
               uint16_t *dst_c = (uint16_t *)tmp_cor;
               for (unsigned t = 0; t < ntris; t++) {
                  unsigned src = ord_a[t] * 3;
                  tmp_idx[t * 3 + 0] = p_idx[src + 0];
                  tmp_idx[t * 3 + 1] = p_idx[src + 1];
                  tmp_idx[t * 3 + 2] = p_idx[src + 2];
                  dst_c[t * 3 + 0] = nc[src + 0];
                  dst_c[t * 3 + 1] = nc[src + 1];
                  dst_c[t * 3 + 2] = nc[src + 2];
               }
               memcpy((uint16_t *)mesh->corners + p_begin * 3, tmp_cor, (size_t)ntris * 3 * 2u);
            } else {
               uint32_t *dst_c = (uint32_t *)tmp_cor;
               for (unsigned t = 0; t < ntris; t++) {
                  unsigned src = ord_a[t] * 3;
                  tmp_idx[t * 3 + 0] = p_idx[src + 0];
                  tmp_idx[t * 3 + 1] = p_idx[src + 1];
                  tmp_idx[t * 3 + 2] = p_idx[src + 2];
                  dst_c[t * 3 + 0] = wc[src + 0];
                  dst_c[t * 3 + 1] = wc[src + 1];
                  dst_c[t * 3 + 2] = wc[src + 2];
               }
               memcpy((uint32_t *)mesh->corners + p_begin * 3, tmp_cor, (size_t)ntris * 3 * 4u);
            }
            memcpy(p_idx, tmp_idx, (size_t)ntris * 3 * sizeof(uint16_t));
         }
      }
      free(keys);
      free(ord_a);
      free(ord_b);
      free(tmp_idx);
      free(tmp_cor);
   }
   /* Precompute exact object-space triangle planes (N, D = -N.p0) and 32-tri
    * cluster-centered unit normal cones for zero-projection 4D plane culling. */
   const uint16_t *narrow_c = (const uint16_t *)mesh->corners;
   const uint32_t *wide_c = (const uint32_t *)mesh->corners;
   for (unsigned k = 0; k < 3; k++) {
      mesh->pos_lo[k] = FLT_MAX;
      mesh->pos_hi[k] = -FLT_MAX;
   }
   mesh->all_planes_valid = true;
   unsigned ci = 0;
   for (unsigned part = 0; part < 2; part++) {
      unsigned p_begin = part == 0 ? 0 : first_tris;
      unsigned p_end = part == 0 ? first_tris : total_tris;
      for (unsigned tb = p_begin; tb < p_end; tb += native_cull_cluster_tris) {
         unsigned te = MIN2(tb + native_cull_cluster_tris, p_end);
         struct native_cull_cone *cone = &mesh->cones[ci];
         struct native_cull_box *box = &mesh->cluster_boxes[ci];
         ci++;
         cone->tri_count = (uint16_t)(te - tb);
         bool plane_valid = true, cone_valid = true, unit_valid = true;
         for (unsigned k = 0; k < 3; k++) {
            box->pos_lo[k] = FLT_MAX;
            box->pos_hi[k] = -FLT_MAX;
            cone->n_lo[k] = FLT_MAX;
            cone->n_hi[k] = -FLT_MAX;
         }
         cone->d_lo = FLT_MAX;
         cone->d_hi = -FLT_MAX;
         cone->inv_min_N = 0.0f;
         cone->max_N = 0.0f;
         cone->max_L_over_N = 0.0f;
         cone->max_L = 0.0f;
         float min_N = FLT_MAX, max_N = 0.0f, min_L = FLT_MAX;
         bool has_uncertain = false;
         for (unsigned t = tb; t < te; t++) {
            unsigned i0 = narrow ? narrow_c[3 * t + 0] : wide_c[3 * t + 0];
            unsigned i1 = narrow ? narrow_c[3 * t + 1] : wide_c[3 * t + 1];
            unsigned i2 = narrow ? narrow_c[3 * t + 2] : wide_c[3 * t + 2];
            const float *p0 = mesh->position[i0];
            const float *p1 = mesh->position[i1];
            const float *p2 = mesh->position[i2];
            if (point_boxes) {
               for (unsigned k = 0; k < 3; k++) {
                  box->pos_lo[k] = MIN2(box->pos_lo[k], MIN2(point_boxes[i0].lo[k], MIN2(point_boxes[i1].lo[k], point_boxes[i2].lo[k])));
                  box->pos_hi[k] = MAX2(box->pos_hi[k], MAX2(point_boxes[i0].hi[k], MAX2(point_boxes[i1].hi[k], point_boxes[i2].hi[k])));
               }
            } else {
               for (unsigned k = 0; k < 3; k++) {
                  box->pos_lo[k] = MIN2(box->pos_lo[k], MIN2(p0[k], MIN2(p1[k], p2[k])));
                  box->pos_hi[k] = MAX2(box->pos_hi[k], MAX2(p0[k], MAX2(p1[k], p2[k])));
               }
            }
         }
         for (unsigned k = 0; k < 3; k++)
            cone->center[k] = (float)(0.5 * ((double)box->pos_lo[k] + (double)box->pos_hi[k]));
         unsigned nondeg = 0;
         for (unsigned t = tb; t < te; t++) {
            unsigned i0 = narrow ? narrow_c[3 * t + 0] : wide_c[3 * t + 0];
            unsigned i1 = narrow ? narrow_c[3 * t + 1] : wide_c[3 * t + 1];
            unsigned i2 = narrow ? narrow_c[3 * t + 2] : wide_c[3 * t + 2];
            if (mesh->point_uncertain &&
                (mesh->point_uncertain[i0] || mesh->point_uncertain[i1] || mesh->point_uncertain[i2])) {
               /* Keep any triangle touching a near-discontinuity derived vertex. */
               cone_valid = false;
               unit_valid = false;
               has_uncertain = true;
               mesh->planes[t >> 2].nx[t & 3] = 0.0f;
               mesh->planes[t >> 2].ny[t & 3] = 0.0f;
               mesh->planes[t >> 2].nz[t & 3] = 0.0f;
               mesh->planes[t >> 2].d[t & 3]  = 0.0f;
               mesh->tri_L[t]                 = 1e30f;
               continue;
            }
            const float *p0 = mesh->position[i0];
            const float *p1 = mesh->position[i1];
            const float *p2 = mesh->position[i2];
            double e1x = (double)p1[0] - p0[0], e1y = (double)p1[1] - p0[1], e1z = (double)p1[2] - p0[2];
            double e2x = (double)p2[0] - p0[0], e2y = (double)p2[1] - p0[1], e2z = (double)p2[2] - p0[2];
            double pl[4] = {
               e1y * e2z - e1z * e2y,
               e1z * e2x - e1x * e2z,
               e1x * e2y - e1y * e2x,
               0.0,
            };
            pl[3] = -(pl[0] * p0[0] + pl[1] * p0[1] + pl[2] * p0[2]);
            double L = sqrt(e1x * e1x + e1y * e1y + e1z * e1z) +
                       sqrt(e2x * e2x + e2y * e2y + e2z * e2z);
            double normN = sqrt(pl[0] * pl[0] + pl[1] * pl[1] + pl[2] * pl[2]);
            if (!isfinite(pl[0]) || !isfinite(pl[1]) || !isfinite(pl[2]) ||
                !isfinite(pl[3]) || !isfinite(L) || !isfinite(normN) ||
                fabs(pl[0]) > 1e18 || fabs(pl[1]) > 1e18 || fabs(pl[2]) > 1e18 ||
                fabs(pl[3]) > 1e18 || L > 1e12 || normN > 1e18) {
               plane_valid = false;
               cone_valid = false;
               unit_valid = false;
            }
            mesh->planes[t >> 2].nx[t & 3] = (float)pl[0];
            mesh->planes[t >> 2].ny[t & 3] = (float)pl[1];
            mesh->planes[t >> 2].nz[t & 3] = (float)pl[2];
            mesh->planes[t >> 2].d[t & 3]  = (float)pl[3];
            float fL = (float)L;
            mesh->tri_L[t]                 = fL;
            if (fL < min_L) min_L = fL;
            if (fL > cone->max_L) cone->max_L = fL;
            float fn = (float)normN;
            if (fn > max_N) max_N = fn;
            if (!unit_valid)
               continue;
            if (normN == 0.0) {
               /* Exact degenerate triangle (dot == 0 <= thr) is always kept. */
               cone_valid = false;
            } else if (normN > 1e-30) {
               double invN = 1.0 / normN;
               double nh[3] = {pl[0] * invN, pl[1] * invN, pl[2] * invN};
               double dh = -(nh[0] * ((double)p0[0] - (double)cone->center[0]) +
                             nh[1] * ((double)p0[1] - (double)cone->center[1]) +
                             nh[2] * ((double)p0[2] - (double)cone->center[2]));
               if (!isfinite(nh[0]) || !isfinite(nh[1]) || !isfinite(nh[2]) ||
                   !isfinite(dh) || fabs(dh) > 1e12) {
                  cone_valid = false;
                  unit_valid = false;
               } else {
                  nondeg++;
                  for (unsigned k = 0; k < 3; k++) {
                     float fk = (float)nh[k];
                     if (fk < cone->n_lo[k]) cone->n_lo[k] = fk;
                     if (fk > cone->n_hi[k]) cone->n_hi[k] = fk;
                  }
                  float fdh = (float)dh;
                  if (fdh < cone->d_lo) cone->d_lo = fdh;
                  if (fdh > cone->d_hi) cone->d_hi = fdh;
                  if (normN > 1e-12 && isfinite(L * invN) && L * invN < 1e9) {
                     if (fn < min_N) min_N = fn;
                     float fln = (float)(L * invN);
                     if (fln > cone->max_L_over_N) cone->max_L_over_N = fln;
                  } else {
                     cone_valid = false;
                  }
               }
            } else {
               cone_valid = false;
               unit_valid = false;
            }
         }
         bool uniform_L = false;
         if (!plane_valid) {
            mesh->all_planes_valid = false;
            cone_valid = false;
            unit_valid = false;
         } else {
            cone->max_N = max_N * (1.0f + 4.0f * FLT_EPSILON);
            uniform_L = !has_uncertain && cone->max_L < 1e12f &&
                        min_L > 0.0f && cone->max_L <= 16.0f * min_L;
            if (unit_valid) {
               if (!nondeg) {
                  cone_valid = false;
                  for (unsigned k = 0; k < 3; k++)
                     cone->n_lo[k] = cone->n_hi[k] = 0.0f;
                  cone->d_lo = cone->d_hi = 0.0f;
                  cone->max_N = 0.0f;
               } else if (cone_valid) {
                  double inv_min = (min_N > 0.0f) ? (1.0 / (double)min_N) * (1.0 + 8.0 * FLT_EPSILON) : INFINITY;
                  cone->max_L_over_N *= (1.0f + 4.0f * FLT_EPSILON);
                  if (isfinite(inv_min) && inv_min < 1e30)
                     cone->inv_min_N = (float)inv_min;
                  else
                     cone_valid = false;
               }
            }
         }
         cone->flags = (plane_valid ? NATIVE_CULL_PLANE_VALID : 0) |
                       (cone_valid  ? NATIVE_CULL_CONE_VALID  : 0) |
                       (unit_valid  ? NATIVE_CULL_UNIT_VALID  : 0) |
                       (uniform_L   ? NATIVE_CULL_UNIFORM_L   : 0);
         for (unsigned k = 0; k < 3; k++) {
            mesh->pos_lo[k] = MIN2(mesh->pos_lo[k], box->pos_lo[k]);
            mesh->pos_hi[k] = MAX2(mesh->pos_hi[k], box->pos_hi[k]);
         }
      }
   }
   mesh->pos_radius = -1.0;
   if (mesh->num_clusters > 0 && mesh->all_planes_valid) {
      double r2 = 0.0;
      for (unsigned k = 0; k < 3; k++) {
         mesh->pos_center[k] = 0.5 * ((double)mesh->pos_lo[k] + (double)mesh->pos_hi[k]);
         double half = 0.5 * ((double)mesh->pos_hi[k] - (double)mesh->pos_lo[k]);
         r2 += half * half;
      }
      double r = sqrt(r2) * (1.0 + 16.0 * DBL_EPSILON);
      if (isfinite(r) && r >= 0.0)
         mesh->pos_radius = r;
   }
   free(point_boxes);
   free(table);
   return mesh;
fail:
   free(point_boxes);
   free(table);
   free(mesh);
   return NULL;
}

static void
native_project_clipped_block(struct native_cull_mesh *mesh, const struct native_cull_view *view,
                             unsigned begin, unsigned end, const float e[4], float min_w)
{
   const float (*m)[4] = view->matrix;
   for (unsigned i = begin; i < end; i++) {
      const float *p = mesh->position[i];
      float v[4];
      for (unsigned k = 0; k < 4; k++)
         v[k] = (m[k][0]*p[0] + m[k][1]*p[1]) + (m[k][2]*p[2] + m[k][3]);
      float w = v[3];
      unsigned outside = 0;
      bool interior = w > min_w;
      for (unsigned k = 0; k < 3; k++) {
         float error = e[k] + e[3];
         float low = (k == 2 && view->halfz ? 0 : w) + v[k], high = w - v[k];
         outside |= (unsigned)(low < -error) << (2*k);
         outside |= (unsigned)(high < -error) << (2*k + 1);
         interior &= low > error && high > error;
      }
      float inv = interior ? 1.0f / w : 0.0f;
      mesh->window[i] = (struct native_projected_position){
         v[0] * inv * view->scale[0], v[1] * inv * view->scale[1], outside | (interior << 6)
      };
   }
}

#if NATIVE_CULL_NEON
/* Project whole groups of four positions in a block that needs no clipping.
 * Keep the scalar order of operations so that the results are identical. */
static ALWAYS_INLINE unsigned
native_project_inside_neon(struct native_cull_mesh *mesh, const struct native_cull_view *view,
                           unsigned i, unsigned end)
{
   const float (*m)[4] = view->matrix;
   for (; i + 4 <= end; i += 4) {
      const float32x4x3_t p = vld3q_f32(mesh->position[i]);
      float32x4_t v[3];
      for (unsigned k = 0; k < 3; k++) {
         const float *row = m[k == 2 ? 3 : k];
         v[k] = vaddq_f32(vaddq_f32(vmulq_n_f32(p.val[0], row[0]), vmulq_n_f32(p.val[1], row[1])),
                          vaddq_f32(vmulq_n_f32(p.val[2], row[2]), vdupq_n_f32(row[3])));
      }
      const float32x4_t inv = vdivq_f32(vdupq_n_f32(1.0f), v[2]);
      const float32x4x4_t out = {{
         vmulq_n_f32(vmulq_f32(v[0], inv), view->scale[0]),
         vmulq_n_f32(vmulq_f32(v[1], inv), view->scale[1]),
         vreinterpretq_f32_u32(vdupq_n_u32(64)), vdupq_n_f32(0.0f),
      }};
      vst4q_f32(&mesh->window[i].x, out);
   }
   return i;
}

/* Test four triangles at a time. Each comparison uses the same operations
 * as the scalar loop, including its treatment of NaN. */
static ALWAYS_INLINE unsigned
native_cull_triangles_neon(const struct native_projected_position *restrict window,
                           const void *restrict corners, const uint16_t *restrict indices,
                           uint16_t *restrict out, unsigned *begin, unsigned end,
                           unsigned kept, float sign, bool compact)
{
   unsigned i = *begin;
   for (; i + 12 <= end; i += 12) {
      float32x4_t d[4], e[4];
      uint32x4_t clip[4];
      for (unsigned t = 0; t < 4; t++) {
         const uint16_t *narrow = (const uint16_t *)corners + i + 3 * t;
         const uint32_t *wide = (const uint32_t *)corners + i + 3 * t;
         const float32x4_t a = vld1q_f32(&window[compact ? narrow[0] : wide[0]].x);
         const float32x4_t b = vld1q_f32(&window[compact ? narrow[1] : wide[1]].x);
         const float32x4_t c = vld1q_f32(&window[compact ? narrow[2] : wide[2]].x);
         d[t] = vsubq_f32(b, a);
         e[t] = vsubq_f32(c, a);
         clip[t] = vandq_u32(vandq_u32(vreinterpretq_u32_f32(a), vreinterpretq_u32_f32(b)),
                             vreinterpretq_u32_f32(c));
      }
      const float32x4_t d01 = vcombine_f32(vget_low_f32(d[0]), vget_low_f32(d[1]));
      const float32x4_t d23 = vcombine_f32(vget_low_f32(d[2]), vget_low_f32(d[3]));
      const float32x4_t e01 = vcombine_f32(vget_low_f32(e[0]), vget_low_f32(e[1]));
      const float32x4_t e23 = vcombine_f32(vget_low_f32(e[2]), vget_low_f32(e[3]));
      const float32x4_t dx = vuzp1q_f32(d01, d23), dy = vuzp2q_f32(d01, d23);
      const float32x4_t ex = vuzp1q_f32(e01, e23), ey = vuzp2q_f32(e01, e23);
      const uint32x4_t mask =
         vuzp1q_u32(vcombine_u32(vget_high_u32(clip[0]), vget_high_u32(clip[1])),
                    vcombine_u32(vget_high_u32(clip[2]), vget_high_u32(clip[3])));
      const float32x4_t area = vsubq_f32(vmulq_f32(dx, ey), vmulq_f32(dy, ex));
      const float32x4_t extent =
         vaddq_f32(vaddq_f32(vaddq_f32(vabsq_f32(dx), vabsq_f32(dy)), vabsq_f32(ex)), vabsq_f32(ey));
      const float32x4_t guard = vaddq_f32(vmulq_n_f32(extent, .25f), vdupq_n_f32(.125f));
      const uint32x4_t away = vandq_u32(vtstq_u32(mask, vdupq_n_u32(64)),
                                        vcgtq_f32(vmulq_n_f32(area, sign), guard));
      const uint32x4_t culled = vorrq_u32(vtstq_u32(mask, vdupq_n_u32(63)), away);
      /* Three indices for each kept triangle, as 16-bit lanes. */
      uint64_t advance = vget_lane_u64(vreinterpret_u64_u16(
         vmovn_u32(vbicq_u32(vdupq_n_u32(3), culled))), 0);
      for (unsigned t = 0; t < 4; t++, advance >>= 16) {
         memcpy(out + kept, indices + i + 3 * t, 3 * sizeof(*indices));
         kept += advance & 3;
      }
   }
   *begin = i;
   return kept;
}
#endif

/* Facing is close to random along a mesh, so branching on it mispredicts
 * often. Always store the triangle and advance the output only if it is kept.
 * The output never passes the input, so the extra store stays in bounds. */
static ALWAYS_INLINE unsigned
native_cull_triangle_range(const struct native_projected_position *restrict window,
                           const void *restrict corners, const uint16_t *restrict indices,
                           uint16_t *restrict out, unsigned begin, unsigned end,
                           unsigned kept, float sign, bool compact)
{
#if NATIVE_CULL_NEON
   kept = native_cull_triangles_neon(window, corners, indices, out, &begin, end, kept, sign, compact);
#endif
   for (unsigned i = begin; i < end; i += 3) {
      const uint16_t *narrow = (const uint16_t *)corners + i;
      const uint32_t *wide = (const uint32_t *)corners + i;
      const struct native_projected_position *a = &window[compact ? narrow[0] : wide[0]];
      const struct native_projected_position *b = &window[compact ? narrow[1] : wide[1]];
      const struct native_projected_position *c = &window[compact ? narrow[2] : wide[2]];
      unsigned mask = a->clip & b->clip & c->clip;
      float dx = b->x-a->x, dy = b->y-a->y, ex = c->x-a->x, ey = c->y-a->y;
      float area = dx*ey-dy*ex;
      /* Covers projection, raster subpixel snapping and face arithmetic. */
      float guard = .25f*(fabsf(dx)+fabsf(dy)+fabsf(ex)+fabsf(ey)) + .125f;
      unsigned outside = (mask & 63) != 0;
      unsigned away = (mask >> 6) & (unsigned)(sign * area > guard);
      memcpy(out + kept, indices + i, 3 * sizeof(*indices));
      kept += 3 * ((outside | away) ^ 1);
   }
   return kept;
}

static unsigned
native_cull_triangles(const struct native_cull_mesh *mesh, const struct native_cull_view *view,
                      unsigned begin, unsigned end, unsigned kept, bool compact)
{
   const float sign = view->positive ? 1.0f : -1.0f;
   return compact ?
      native_cull_triangle_range(mesh->window, mesh->corners, mesh->indices, view->indices,
                                 begin, end, kept, sign, true) :
      native_cull_triangle_range(mesh->window, mesh->corners, mesh->indices, view->indices,
                                 begin, end, kept, sign, false);
}

static inline double
native_cull_det3(const double r[3][4], unsigned a, unsigned b, unsigned c)
{
   return r[0][a] * (r[1][b] * r[2][c] - r[1][c] * r[2][b]) -
          r[0][b] * (r[1][a] * r[2][c] - r[1][c] * r[2][a]) +
          r[0][c] * (r[1][a] * r[2][b] - r[1][b] * r[2][a]);
}

static void
native_cull_project_all(struct native_cull_mesh *mesh, const struct native_cull_view *view,
                        const double plane[7][4], const float e[4], float min_w)
{
   const float (*m)[4] = view->matrix;
   for (unsigned begin = 0; begin < mesh->points; begin += native_projection_block) {
      const struct native_projection_bounds *b = &mesh->bounds[begin / native_projection_block];
      unsigned end = MIN2(begin + native_projection_block, mesh->points);
      bool inside = true;
      for (unsigned k = 0; k < 7; k++) {
         double lower = plane[k][3];
         for (unsigned j = 0; j < 3; j++)
            lower += plane[k][j] * (plane[k][j] >= 0 ? b->lo[j] : b->hi[j]);
         if (lower <= (k == 6 ? min_w + e[3] : 2.0 * (e[k/2] + e[3]))) {
            inside = false;
            break;
         }
      }
      if (!inside) {
         native_project_clipped_block(mesh, view, begin, end, e, min_w);
         if (mesh->point_uncertain) {
            for (unsigned i = begin; i < end; i++)
               if (mesh->point_uncertain[i])
                  mesh->window[i].clip = 0;
         }
         continue;
      }
      unsigned i = begin;
#if NATIVE_CULL_NEON
      i = native_project_inside_neon(mesh, view, i, end);
#endif
      for (; i < end; i++) {
         const float *p = mesh->position[i];
         float v[3];
         for (unsigned k = 0; k < 3; k++) {
            const float *row = m[k == 2 ? 3 : k];
            v[k] = (row[0]*p[0] + row[1]*p[1]) + (row[2]*p[2] + row[3]);
         }
         float inv = 1.0f / v[2];
         mesh->window[i] = (struct native_projected_position){
            v[0] * inv * view->scale[0], v[1] * inv * view->scale[1], 64
         };
      }
      if (mesh->point_uncertain) {
         for (unsigned j = begin; j < end; j++)
            if (mesh->point_uncertain[j])
               mesh->window[j].clip = 0;
      }
   }
}

static ALWAYS_INLINE void
native_copy_cluster_indices(uint16_t *restrict dst, const uint16_t *restrict src, unsigned tris)
{
   if (likely(tris == native_cull_cluster_tris)) {
#if NATIVE_CULL_NEON
      const uint8_t *s = (const uint8_t *)src;
      uint8_t *d = (uint8_t *)dst;
      /* 32 tris * 3 uint16_t = 192 bytes (3 cache lines), inline NEON avoids
       * PLT calls and caller-saved vector register spills inside the loop. */
      for (unsigned off = 0; off < 192; off += 64) {
         uint8x16_t v0 = vld1q_u8(s + off + 0);
         uint8x16_t v1 = vld1q_u8(s + off + 16);
         uint8x16_t v2 = vld1q_u8(s + off + 32);
         uint8x16_t v3 = vld1q_u8(s + off + 48);
         vst1q_u8(d + off + 0, v0);
         vst1q_u8(d + off + 16, v1);
         vst1q_u8(d + off + 32, v2);
         vst1q_u8(d + off + 48, v3);
      }
#else
      memcpy(dst, src, native_cull_cluster_tris * 3 * sizeof(uint16_t));
#endif
   } else {
      memcpy(dst, src, tris * 3 * sizeof(uint16_t));
   }
}

static ALWAYS_INLINE unsigned
native_cull_cluster_planes(const struct native_cull_mesh *mesh,
                           const struct native_cull_cone *cone,
                           unsigned tb, uint16_t *restrict out, unsigned kept,
                           const float fsc[4], float g_scale, float g_const)
{
   const struct native_plane4 *restrict planes = mesh->planes;
   const float *restrict pL = mesh->tri_L;
   const uint16_t *restrict indices = mesh->indices;
   const unsigned te = tb + cone->tri_count;
   unsigned t = tb;
#if NATIVE_CULL_NEON
   if ((tb & 3) == 0) {
      const float32x4_t vc0 = vdupq_n_f32(fsc[0]);
      const float32x4_t vc1 = vdupq_n_f32(fsc[1]);
      const float32x4_t vc2 = vdupq_n_f32(fsc[2]);
      const float32x4_t vc3 = vdupq_n_f32(fsc[3]);
      const uint32x4_t vthree = vdupq_n_u32(3);
      if (cone->flags & NATIVE_CULL_UNIFORM_L) {
         const float32x4_t vthr = vdupq_n_f32(g_const + cone->max_L * g_scale);
         for (; t + 8 <= te; t += 8) {
            const struct native_plane4 *p0 = &planes[t >> 2];
            const struct native_plane4 *p1 = p0 + 1;
            float32x4_t d0 = vmulq_f32(vld1q_f32(p0->nx), vc0);
            float32x4_t d1 = vmulq_f32(vld1q_f32(p1->nx), vc0);
            d0 = vfmaq_f32(d0, vld1q_f32(p0->ny), vc1);
            d1 = vfmaq_f32(d1, vld1q_f32(p1->ny), vc1);
            d0 = vfmaq_f32(d0, vld1q_f32(p0->nz), vc2);
            d1 = vfmaq_f32(d1, vld1q_f32(p1->nz), vc2);
            d0 = vfmaq_f32(d0, vld1q_f32(p0->d),  vc3);
            d1 = vfmaq_f32(d1, vld1q_f32(p1->d),  vc3);
            uint64_t adv0 = vget_lane_u64(vreinterpret_u64_u16(
               vmovn_u32(vbicq_u32(vthree, vcgtq_f32(d0, vthr)))), 0);
            uint64_t adv1 = vget_lane_u64(vreinterpret_u64_u16(
               vmovn_u32(vbicq_u32(vthree, vcgtq_f32(d1, vthr)))), 0);
            if (adv0 == 0x0003000300030003ull) {
               memcpy(out + kept, indices + t * 3, 12 * sizeof(uint16_t));
               kept += 12;
            } else if (adv0) {
               for (unsigned k = 0; k < 4; k++, adv0 >>= 16) {
                  memcpy(out + kept, indices + (t + k) * 3, 3 * sizeof(uint16_t));
                  kept += adv0 & 3;
               }
            }
            if (adv1 == 0x0003000300030003ull) {
               memcpy(out + kept, indices + (t + 4) * 3, 12 * sizeof(uint16_t));
               kept += 12;
            } else if (adv1) {
               for (unsigned k = 4; k < 8; k++, adv1 >>= 16) {
                  memcpy(out + kept, indices + (t + k) * 3, 3 * sizeof(uint16_t));
                  kept += adv1 & 3;
               }
            }
         }
         for (; t + 4 <= te; t += 4) {
            const struct native_plane4 *p0 = &planes[t >> 2];
            float32x4_t dot = vmulq_f32(vld1q_f32(p0->nx), vc0);
            dot = vfmaq_f32(dot, vld1q_f32(p0->ny), vc1);
            dot = vfmaq_f32(dot, vld1q_f32(p0->nz), vc2);
            dot = vfmaq_f32(dot, vld1q_f32(p0->d),  vc3);
            uint64_t advance = vget_lane_u64(vreinterpret_u64_u16(
               vmovn_u32(vbicq_u32(vthree, vcgtq_f32(dot, vthr)))), 0);
            if (advance == 0x0003000300030003ull) {
               memcpy(out + kept, indices + t * 3, 12 * sizeof(uint16_t));
               kept += 12;
            } else if (advance) {
               for (unsigned k = 0; k < 4; k++, advance >>= 16) {
                  memcpy(out + kept, indices + (t + k) * 3, 3 * sizeof(uint16_t));
                  kept += advance & 3;
               }
            }
         }
      } else {
         const float32x4_t vg_const = vdupq_n_f32(g_const);
         for (; t + 8 <= te; t += 8) {
            const struct native_plane4 *p0 = &planes[t >> 2];
            const struct native_plane4 *p1 = p0 + 1;
            float32x4_t d0 = vmulq_f32(vld1q_f32(p0->nx), vc0);
            float32x4_t d1 = vmulq_f32(vld1q_f32(p1->nx), vc0);
            d0 = vfmaq_f32(d0, vld1q_f32(p0->ny), vc1);
            d1 = vfmaq_f32(d1, vld1q_f32(p1->ny), vc1);
            d0 = vfmaq_f32(d0, vld1q_f32(p0->nz), vc2);
            d1 = vfmaq_f32(d1, vld1q_f32(p1->nz), vc2);
            d0 = vfmaq_f32(d0, vld1q_f32(p0->d),  vc3);
            d1 = vfmaq_f32(d1, vld1q_f32(p1->d),  vc3);
            float32x4_t t0 = vfmaq_n_f32(vg_const, vld1q_f32(pL + t), g_scale);
            float32x4_t t1 = vfmaq_n_f32(vg_const, vld1q_f32(pL + t + 4), g_scale);
            uint64_t adv0 = vget_lane_u64(vreinterpret_u64_u16(
               vmovn_u32(vbicq_u32(vthree, vcgtq_f32(d0, t0)))), 0);
            uint64_t adv1 = vget_lane_u64(vreinterpret_u64_u16(
               vmovn_u32(vbicq_u32(vthree, vcgtq_f32(d1, t1)))), 0);
            if (adv0 == 0x0003000300030003ull) {
               memcpy(out + kept, indices + t * 3, 12 * sizeof(uint16_t));
               kept += 12;
            } else if (adv0) {
               for (unsigned k = 0; k < 4; k++, adv0 >>= 16) {
                  memcpy(out + kept, indices + (t + k) * 3, 3 * sizeof(uint16_t));
                  kept += adv0 & 3;
               }
            }
            if (adv1 == 0x0003000300030003ull) {
               memcpy(out + kept, indices + (t + 4) * 3, 12 * sizeof(uint16_t));
               kept += 12;
            } else if (adv1) {
               for (unsigned k = 4; k < 8; k++, adv1 >>= 16) {
                  memcpy(out + kept, indices + (t + k) * 3, 3 * sizeof(uint16_t));
                  kept += adv1 & 3;
               }
            }
         }
         for (; t + 4 <= te; t += 4) {
            const struct native_plane4 *p0 = &planes[t >> 2];
            float32x4_t dot = vmulq_f32(vld1q_f32(p0->nx), vc0);
            dot = vfmaq_f32(dot, vld1q_f32(p0->ny), vc1);
            dot = vfmaq_f32(dot, vld1q_f32(p0->nz), vc2);
            dot = vfmaq_f32(dot, vld1q_f32(p0->d),  vc3);
            float32x4_t thr = vfmaq_n_f32(vg_const, vld1q_f32(pL + t), g_scale);
            uint64_t advance = vget_lane_u64(vreinterpret_u64_u16(
               vmovn_u32(vbicq_u32(vthree, vcgtq_f32(dot, thr)))), 0);
            if (advance == 0x0003000300030003ull) {
               memcpy(out + kept, indices + t * 3, 12 * sizeof(uint16_t));
               kept += 12;
            } else if (advance) {
               for (unsigned k = 0; k < 4; k++, advance >>= 16) {
                  memcpy(out + kept, indices + (t + k) * 3, 3 * sizeof(uint16_t));
                  kept += advance & 3;
               }
            }
         }
      }
   }
#endif
   for (; t < te; t++) {
      const struct native_plane4 *pg = &planes[t >> 2];
      unsigned lane = t & 3;
      float dot = pg->nx[lane] * fsc[0] + pg->ny[lane] * fsc[1] +
                  pg->nz[lane] * fsc[2] + pg->d[lane] * fsc[3];
      float thr = g_const + pL[t] * g_scale;
      memcpy(out + kept, indices + t * 3, 3 * sizeof(uint16_t));
      kept += (dot > thr) ? 0u : 3u;
   }
   return kept;
}

struct native_cull_params {
   float e[4], min_w;
   double plane[7][4];
   double sc[4];
   double K_xy;
   double g_scale, g_base, eps_per_N;
   bool minors_ok, all_outside, mesh_all_inside;
};

static void
native_cull_eval_view(const struct native_cull_mesh *mesh, const float m[4][4],
                      const float scale[2], bool positive, bool halfz,
                      struct native_cull_params *out)
{
   const float e_mul = mesh->derived_id ? 64.0f : 32.0f;
   for (unsigned k = 0; k < 4; k++) {
      float sum = fabsf(m[k][3]) + 1;
      for (unsigned j = 0; j < 3; j++)
         sum += mesh->extent[j] * fabsf(m[k][j]);
      out->e[k] = e_mul * FLT_EPSILON * sum;
   }
   out->min_w = MAX2((out->e[0] + out->e[3]) * fabsf(scale[0]),
                     (out->e[1] + out->e[3]) * fabsf(scale[1])) / .03f + out->e[3];
   for (unsigned j = 0; j < 4; j++) {
      for (unsigned k = 0; k < 3; k++) {
         out->plane[2*k][j] = (k == 2 && halfz ? 0.0 : (double)m[3][j]) + m[k][j];
         out->plane[2*k+1][j] = (double)m[3][j] - m[k][j];
      }
      out->plane[6][j] = m[3][j];
   }

   /* Exact signed 3x3 minors of R = [sx*m0; sy*m1; m3]: for any in-frustum
    * triangle (w0,w1,w2 > 0), w0*w1*w2 * screen_area == c . (Nx, Ny, Nz, D). */
   double r[3][4];
   for (unsigned j = 0; j < 4; j++) {
      r[0][j] = (double)m[0][j] * (double)scale[0];
      r[1][j] = (double)m[1][j] * (double)scale[1];
      r[2][j] = (double)m[3][j];
   }
   const double sign_d = positive ? 1.0 : -1.0;
   out->sc[0] =  sign_d * native_cull_det3(r, 1, 2, 3);
   out->sc[1] = -sign_d * native_cull_det3(r, 0, 2, 3);
   out->sc[2] =  sign_d * native_cull_det3(r, 0, 1, 3);
   out->sc[3] = -sign_d * native_cull_det3(r, 0, 1, 2);
   const double norm_r0 = sqrt(r[0][0]*r[0][0] + r[0][1]*r[0][1] + r[0][2]*r[0][2]);
   const double norm_r1 = sqrt(r[1][0]*r[1][0] + r[1][1]*r[1][1] + r[1][2]*r[1][2]);
   const double norm_r2 = sqrt(r[2][0]*r[2][0] + r[2][1]*r[2][1] + r[2][2]*r[2][2]);
   out->K_xy = norm_r0 + norm_r1 +
      (fabs((double)scale[0]) + fabs((double)scale[1])) * norm_r2;
   out->minors_ok = isfinite(out->sc[0]) && isfinite(out->sc[1]) &&
                    isfinite(out->sc[2]) && isfinite(out->sc[3]) && isfinite(out->K_xy);
   out->all_outside = false;
   out->g_scale = 0.0;
   out->g_base = 0.0;
   out->eps_per_N = 0.0;

   /* Test the whole mesh AABB once against all 6 frustum planes and W bounds. */
   const float fsc[4] = {(float)out->sc[0], (float)out->sc[1], (float)out->sc[2], (float)out->sc[3]};
   bool mesh_all_inside = out->minors_ok && mesh->all_planes_valid && mesh->num_clusters > 0 &&
                          fabsf(fsc[0]) < 1e15f && fabsf(fsc[1]) < 1e15f &&
                          fabsf(fsc[2]) < 1e15f && fabsf(fsc[3]) < 1e15f;
   if (mesh->num_clusters > 0) {
      for (unsigned k = 0; k < 6; k++) {
         double upper = out->plane[k][3], lower = out->plane[k][3];
         for (unsigned j = 0; j < 3; j++) {
            double pj = out->plane[k][j];
            if (pj >= 0.0) {
               upper += pj * mesh->pos_hi[j];
               lower += pj * mesh->pos_lo[j];
            } else {
               upper += pj * mesh->pos_lo[j];
               lower += pj * mesh->pos_hi[j];
            }
         }
         double margin = (double)out->e[k / 2] + (double)out->e[3];
         if (upper < -margin) {
            out->all_outside = true;
            out->mesh_all_inside = false;
            return;
         }
         if (lower <= 2.0 * margin)
            mesh_all_inside = false;
      }
   }
   if (mesh_all_inside) {
      double w_lo = out->plane[6][3], w_hi = out->plane[6][3];
      for (unsigned j = 0; j < 3; j++) {
         double pj = out->plane[6][j];
         if (pj >= 0.0) {
            w_lo += pj * mesh->pos_lo[j];
            w_hi += pj * mesh->pos_hi[j];
         } else {
            w_lo += pj * mesh->pos_hi[j];
            w_hi += pj * mesh->pos_lo[j];
         }
      }
      w_lo -= out->e[3];
      w_hi += out->e[3];
      if (w_lo > (double)out->min_w + out->e[3] && w_hi < 1e6) {
         const double w_hi3 = w_hi * w_hi * w_hi;
         out->g_scale = (mesh->derived_id ? 0.29 : 0.26) * (w_hi3 / w_lo) * out->K_xy;
         out->g_base = (mesh->derived_id ? 0.21 : 0.14) * w_hi3;
         if (!isfinite(out->g_scale) || !isfinite(out->g_base) ||
             !(out->g_scale < 1e15) || !(out->g_base < 1e15))
            mesh_all_inside = false;
      } else {
         mesh_all_inside = false;
      }
   }
   const double extent_sum_d = (double)mesh->extent[0] + (double)mesh->extent[1] + (double)mesh->extent[2];
   out->eps_per_N = 64.0 * FLT_EPSILON *
      (fabs((double)fsc[0]) + fabs((double)fsc[1]) + fabs((double)fsc[2]) +
       fabs((double)fsc[3]) * extent_sum_d);
   if (mesh_all_inside && (!isfinite(out->eps_per_N) || !(out->eps_per_N < 1e15)))
      mesh_all_inside = false;
   out->mesh_all_inside = mesh_all_inside;
}

static bool
native_cull_view_matches_bounded(const struct native_cull_mesh *mesh,
                                 const struct native_cull_view *view,
                                 const struct native_cull_params *p, bool positive)
{
   if (!view->bounded || !p->mesh_all_inside || view->positive != positive ||
       mesh->pos_radius < 0.0 || !(view->pad_per_N > 0.0))
      return false;
   const double *c = mesh->pos_center;
   const double R = mesh->pos_radius;
   const double u0[4] = {
      view->sc[0] - view->sc[3] * c[0],
      view->sc[1] - view->sc[3] * c[1],
      view->sc[2] - view->sc[3] * c[2],
      view->sc[3] * R,
   };
   const double u[4] = {
      p->sc[0] - p->sc[3] * c[0],
      p->sc[1] - p->sc[3] * c[1],
      p->sc[2] - p->sc[3] * c[2],
      p->sc[3] * R,
   };
   const double denom = u0[0]*u0[0] + u0[1]*u0[1] + u0[2]*u0[2] + u0[3]*u0[3];
   if (!(denom > 0.0) || !isfinite(denom))
      return false;
   const double alpha = (u[0]*u0[0] + u[1]*u0[1] + u[2]*u0[2] + u[3]*u0[3]) / denom;
   if (!(alpha > 0.0) || !isfinite(alpha))
      return false;
   if (alpha * view->g_scale_cap < p->g_scale || alpha * view->g_base_cap < p->g_base)
      return false;
   const double ds0 = p->sc[0] - alpha * view->sc[0];
   const double ds1 = p->sc[1] - alpha * view->sc[1];
   const double ds2 = p->sc[2] - alpha * view->sc[2];
   const double ds3 = p->sc[3] - alpha * view->sc[3];
   const double d0 = ds0 - ds3 * c[0];
   const double d1 = ds1 - ds3 * c[1];
   const double d2 = ds2 - ds3 * c[2];
   const double shift = sqrt(d0*d0 + d1*d1 + d2*d2) + fabs(ds3) * R;
   return isfinite(shift) && shift + p->eps_per_N <= 0.99 * alpha * view->pad_per_N;
}

static ATTRIBUTE_NOINLINE void
native_cull_build_view(struct native_cull_mesh *mesh, struct native_cull_view *view,
                       unsigned count, const struct native_cull_params *p)
{
   view->bounded = false;
   if (p->all_outside) {
      view->kept = 0;
      view->first_kept = 0;
      mesh->window_serial = 0;
      return;
   }
   const float *e = p->e;
   const float min_w = p->min_w;
   const double (*plane)[4] = p->plane;
   const double *sc = p->sc;
   const float fsc[4] = {(float)sc[0], (float)sc[1], (float)sc[2], (float)sc[3]};
   const double K_xy = p->K_xy;
   const bool minors_ok = p->minors_ok;

   const bool compact = mesh->points <= UINT16_MAX + 1u;
   const unsigned first = mesh->first_count % 3 ? count : MIN2(mesh->first_count, count);
   bool projected = false;
   unsigned kept = 0;
   view->first_kept = 0;

   const double extent_sum_d = (double)mesh->extent[0] + (double)mesh->extent[1] + (double)mesh->extent[2];
   if (p->mesh_all_inside) {
      const float afsc012 = fabsf(fsc[0]) + fabsf(fsc[1]) + fabsf(fsc[2]);
      const float afsc3 = fabsf(fsc[3]);
      float g_scale_f = (float)p->g_scale;
      float g_base_f = (float)p->g_base;
      float eps_per_N = (float)p->eps_per_N;
      /* Pad the 4D culling threshold by a translation- and scale-invariant
       * relative angular margin so nearby in-frustum views reuse this exact
       * conservative index list across consecutive frames without drift. */
      if (mesh->pos_radius >= 0.0) {
         const double *c = mesh->pos_center;
         const double u0 = sc[0] - sc[3] * c[0];
         const double u1 = sc[1] - sc[3] * c[1];
         const double u2 = sc[2] - sc[3] * c[2];
         const double ref_mag = sqrt(u0*u0 + u1*u1 + u2*u2) + fabs(sc[3]) * mesh->pos_radius;
         const double pad_per_N = 0.04 * ref_mag;
         const double g_scale_cap = p->g_scale * 1.25;
         const double g_base_cap = p->g_base * 1.25;
         const float pg_scale = (float)(g_scale_cap * 1.0001);
         const float pg_base = (float)(g_base_cap * 1.0001);
         const float peps = (float)((p->eps_per_N + pad_per_N) * 1.0001);
         if (isfinite(pad_per_N) && pad_per_N >= 1e-30 &&
             isfinite(pg_scale) && pg_scale < 1e15f &&
             isfinite(pg_base) && pg_base < 1e15f &&
             isfinite(peps) && peps < 1e15f) {
            g_scale_f = pg_scale;
            g_base_f = pg_base;
            eps_per_N = peps;
            memcpy(view->sc, sc, sizeof(view->sc));
            view->g_scale_cap = g_scale_cap;
            view->g_base_cap = g_base_cap;
            view->pad_per_N = pad_per_N;
            view->bounded = true;
         }
      }
      const float u_eps = 128.0f * FLT_EPSILON;
      const struct native_cull_cone *restrict cones = mesh->cones;
      for (unsigned ci = 0, tri_begin = 0; ci < mesh->num_clusters; ci++) {
         if (ci == mesh->first_clusters && first < count)
            view->first_kept = kept;
         const struct native_cull_cone *cone = &cones[ci];
         const unsigned tb = tri_begin;
         const unsigned tcnt = cone->tri_count;
         tri_begin += tcnt;
         const float g_const_f = g_base_f + cone->max_N * eps_per_N;
         if (cone->flags & NATIVE_CULL_UNIT_VALID) {
            const float V0 = fsc[0] - fsc[3] * cone->center[0];
            const float V1 = fsc[1] - fsc[3] * cone->center[1];
            const float V2 = fsc[2] - fsc[3] * cone->center[2];
            const float a0 = V0 * cone->n_lo[0], b0 = V0 * cone->n_hi[0];
            const float a1 = V1 * cone->n_lo[1], b1 = V1 * cone->n_hi[1];
            const float a2 = V2 * cone->n_lo[2], b2 = V2 * cone->n_hi[2];
            const float a3 = fsc[3] * cone->d_lo, b3 = fsc[3] * cone->d_hi;
            const float u_lo = fminf(a0, b0) + fminf(a1, b1) + fminf(a2, b2) + fminf(a3, b3);
            const float u_hi = fmaxf(a0, b0) + fmaxf(a1, b1) + fmaxf(a2, b2) + fmaxf(a3, b3);
            const float u_mag = fmaxf(fabsf(a0), fabsf(b0)) + fmaxf(fabsf(a1), fabsf(b1)) +
                                fmaxf(fabsf(a2), fabsf(b2)) + fmaxf(fabsf(a3), fabsf(b3));
            const float v_err = afsc012 +
                                afsc3 * (fabsf(cone->center[0]) + fabsf(cone->center[1]) + fabsf(cone->center[2]));
            const float u_err = u_eps * (u_mag + v_err) + 1e-5f * v_err;
            if ((cone->flags & NATIVE_CULL_CONE_VALID) &&
                (u_lo - u_err) > g_scale_f * cone->max_L_over_N + g_const_f * cone->inv_min_N)
               continue;
            if ((u_hi + u_err) <= 0.0f ||
                (u_hi + u_err) * cone->max_N <= g_const_f) {
               native_copy_cluster_indices(view->indices + kept, mesh->indices + tb * 3, tcnt);
               kept += tcnt * 3;
               continue;
            }
         }
         kept = native_cull_cluster_planes(mesh, cone, tb, view->indices,
                                           kept, fsc, g_scale_f, g_const_f);
      }
      view->kept = kept;
      mesh->window_serial = 0;
      return;
   }

   const double eps_per_N_d = 64.0 * FLT_EPSILON * (
      fabs(sc[0]) + fabs(sc[1]) + fabs(sc[2]) + fabs(sc[3]) * extent_sum_d);
   for (unsigned ci = 0, tri_begin = 0; ci < mesh->num_clusters; ci++) {
      if (ci == mesh->first_clusters && first < count)
         view->first_kept = kept;
      const struct native_cull_cone *cone = &mesh->cones[ci];
      const struct native_cull_box *box = &mesh->cluster_boxes[ci];
      const unsigned tb = tri_begin;
      const unsigned tcnt = cone->tri_count;
      tri_begin += tcnt;
      bool outside_all = false;
      bool inside = minors_ok && (cone->flags & NATIVE_CULL_PLANE_VALID);
      for (unsigned k = 0; k < 6; k++) {
         double upper = plane[k][3], lower = plane[k][3];
         for (unsigned j = 0; j < 3; j++) {
            double pj = plane[k][j];
            if (pj >= 0.0) {
               upper += pj * box->pos_hi[j];
               lower += pj * box->pos_lo[j];
            } else {
               upper += pj * box->pos_lo[j];
               lower += pj * box->pos_hi[j];
            }
         }
         double margin = (double)e[k / 2] + (double)e[3];
         if (upper < -margin) {
            outside_all = true;
            break;
         }
         if (lower <= 2.0 * margin)
            inside = false;
      }
      if (outside_all)
         continue;

      double w_lo = plane[6][3], w_hi = plane[6][3];
      for (unsigned j = 0; j < 3; j++) {
         double pj = plane[6][j];
         if (pj >= 0.0) {
            w_lo += pj * box->pos_lo[j];
            w_hi += pj * box->pos_hi[j];
         } else {
            w_lo += pj * box->pos_hi[j];
            w_hi += pj * box->pos_lo[j];
         }
      }
      w_lo -= e[3];
      w_hi += e[3];
      if (inside && w_lo > (double)min_w + e[3] && w_hi < 1e6) {
         const double w_hi3 = w_hi * w_hi * w_hi;
         const double g_scale_d = (mesh->derived_id ? 0.29 : 0.26) * (w_hi3 / w_lo) * K_xy;
         const double eps_plane = eps_per_N_d * (double)cone->max_N;
         const double g_const_d = (mesh->derived_id ? 0.21 : 0.14) * w_hi3 + eps_plane;
         if (isfinite(g_scale_d) && isfinite(g_const_d) && g_scale_d < 1e18 && g_const_d < 1e18) {
            if (cone->flags & NATIVE_CULL_UNIT_VALID) {
               const double V[3] = {
                  sc[0] - sc[3] * (double)cone->center[0],
                  sc[1] - sc[3] * (double)cone->center[1],
                  sc[2] - sc[3] * (double)cone->center[2],
               };
               double u_lo = 0.0, u_hi = 0.0;
               double u_mag = fabs(sc[3]) * MAX2(fabs((double)cone->d_lo), fabs((double)cone->d_hi));
               double v_err = 0.0;
               for (unsigned k = 0; k < 3; k++) {
                  double a = V[k] * (double)cone->n_lo[k];
                  double b = V[k] * (double)cone->n_hi[k];
                  u_lo += MIN2(a, b);
                  u_hi += MAX2(a, b);
                  u_mag += fabs(V[k]) * MAX2(fabs((double)cone->n_lo[k]), fabs((double)cone->n_hi[k]));
                  v_err += fabs(sc[k]) + fabs(sc[3] * (double)cone->center[k]);
               }
               {
                  double a = sc[3] * (double)cone->d_lo;
                  double b = sc[3] * (double)cone->d_hi;
                  u_lo += MIN2(a, b);
                  u_hi += MAX2(a, b);
               }
               const double u_err = 64.0 * FLT_EPSILON * (u_mag + v_err) + 1e-6 * v_err;
               if ((cone->flags & NATIVE_CULL_CONE_VALID) &&
                   (u_lo - u_err) > g_scale_d * (double)cone->max_L_over_N + g_const_d * (double)cone->inv_min_N)
                  continue;
               if ((u_hi + u_err) <= 0.0 ||
                   (u_hi + u_err) * (double)cone->max_N <= g_const_d) {
                  native_copy_cluster_indices(view->indices + kept, mesh->indices + tb * 3, tcnt);
                  kept += tcnt * 3;
                  continue;
               }
            }
            kept = native_cull_cluster_planes(mesh, cone, tb, view->indices,
                                              kept, fsc, (float)g_scale_d, (float)g_const_d);
            continue;
         }
      }

      if (!projected) {
         native_cull_project_all(mesh, view, plane, e, min_w);
         projected = true;
      }
      kept = native_cull_triangles(mesh, view, tb * 3, (tb + tcnt) * 3, kept, compact);
   }
   view->kept = kept;
   mesh->window_serial = projected ? view->serial : 0;
}

/* The culling pass already projected the unique positions. At positive W
 * a clipped triangle lies inside its projected vertices' rectangle. */
static bool
native_projected_damage(const struct native_cull_mesh *mesh, const struct native_cull_view *view,
                        const struct pvr_native_viewport *vp, unsigned width, unsigned height,
                        struct pipe_scissor_state *box)
{
   if (!view || mesh->derived_id || mesh->window_serial != view->serial ||
       memcmp(view->scale, vp->scale, sizeof(view->scale)))
      return false;
   double error[3];
   for (unsigned k = 0; k < 3; k++) {
      const float *row = view->matrix[k == 2 ? 3 : k];
      double mag = fabs(row[3]) + 1;
      for (unsigned j = 0; j < 3; j++)
         mag += fabs(row[j]) * mesh->extent[j];
      error[k] = 32 * FLT_EPSILON * mag;
   }
   float minx = FLT_MAX, miny = FLT_MAX, maxx = -FLT_MAX, maxy = -FLT_MAX;
   for (unsigned i = 0; i < mesh->points; i++) {
      const struct native_projected_position *p = mesh->window + i;
      float x = p->x, y = p->y;
      if (!(p->clip & 64)) {
         const float *pos = mesh->position[i];
         double v[3];
         for (unsigned k = 0; k < 3; k++) {
            const float *m = view->matrix[k == 2 ? 3 : k];
            v[k] = m[3] + (double)m[0]*pos[0] + (double)m[1]*pos[1] + (double)m[2]*pos[2];
         }
         double w = v[2] - error[2];
         if (w <= 0)
            return false;
         for (unsigned k = 0; k < 2; k++) {
            double ratio = v[k] / v[2];
            if (fabs(ratio) > 2 || (error[k] + fabs(ratio)*error[2]) * fabs(vp->scale[k]) > w)
               return false;
         }
         x = v[0] / v[2] * vp->scale[0];
         y = v[1] / v[2] * vp->scale[1];
      }
      minx = MIN2(minx,x);
      maxx = MAX2(maxx,x);
      miny = MIN2(miny,y);
      maxy = MAX2(maxy,y);
   }
   struct pipe_scissor_state bounds = {
      .minx = CLAMP(floor((double)minx + vp->translate[0] - 2), 0, width),
      .miny = CLAMP(floor((double)miny + vp->translate[1] - 2), 0, height),
      .maxx = CLAMP(ceil((double)maxx + vp->translate[0] + 2), 0, width),
      .maxy = CLAMP(ceil((double)maxy + vp->translate[1] + 2), 0, height),
   };
   if (bounds.minx >= bounds.maxx || bounds.miny >= bounds.maxy)
      return false;
   *box = bounds;
   return true;
}

static ATTRIBUTE_NOINLINE struct native_cull_view *
native_prepare_packed_cull(struct native_screen *screen, struct native_vertex_cache *cache,
                           struct native_context *ctx,
                           unsigned count, uint64_t indices, bool allow_reorder)
{
   if (!cache)
      return NULL;
   const struct pipe_rasterizer_state *r = ctx->rasterizer;
   if (!r || (r->cull_face != PIPE_FACE_FRONT && r->cull_face != PIPE_FACE_BACK) ||
       r->rasterizer_discard || r->fill_front != PIPE_POLYGON_MODE_FILL ||
       r->fill_back != PIPE_POLYGON_MODE_FILL || r->poly_smooth || r->conservative_raster_mode ||
       !r->depth_clip_near || !r->depth_clip_far || r->depth_clamp || r->clip_plane_enable ||
       ctx->vs->info.vs.window_space_position || ctx->vs->info.clip_distance_array_size ||
       ctx->vs->info.cull_distance_array_size ||
       (ctx->vs->info.outputs_written & (VARYING_BIT_LAYER | VARYING_BIT_VIEWPORT)) ||
       !ctx->vs->info.first_ubo_is_default_ubo ||
       !ctx->has_viewport || ctx->invalid_viewport || cache->output_count != 1 ||
       count % 3 || count < native_cull_min_verts || count > (1u << 20) || !cache->unique ||
       cache->vertices != count || cache->index_size != 2)
      return NULL;
   size_t index_offset = 0;
   if (indices == cache->bo.address + cache->index_offset)
      index_offset = cache->index_offset;
   else if (cache->spatial_index_offset &&
            indices == cache->bo.address + cache->spatial_index_offset)
      index_offset = cache->spatial_index_offset;
   else
      return NULL;
   for (unsigned k = 0; k < 2; k++) {
      float size = fabsf(ctx->viewport.scale[k]);
      if (!(size > 0 && size <= 8192 && fabsf(ctx->viewport.translate[k]) <= 8192))
         return NULL;
   }

   const struct native_clip_transform *t = native_get_linear_clip_transform(ctx);
   const struct native_derived_clip_transform *dt = t ? NULL : native_get_derived_clip_transform(ctx);
   if (dt)
      t = &dt->transform;
   if (!t || t->present[0] != 15 || t->present[1] != 15 ||
       t->present[2] != 15 || t->present[3] != 15)
      return NULL;
   float m[4][4];
   const uint32_t *words = native_uniform_data(&ctx->vertex_uniforms);
   for (unsigned k = 0; k < 4; k++) {
      for (unsigned j = 0; j < 4; j++) {
         if (t->words[k][j] >= ctx->vertex_uniforms.dwords)
            return NULL;
         m[k][j] = uif(words[t->words[k][j]]);
         if (!(fabs(m[k][j]) < 1e12f))
            return NULL;
      }
   }
   if (dt) {
      for (unsigned i = 0; i < dt->prog.num_ubos; i++) {
         if (dt->prog.ubo_words[i] >= ctx->vertex_uniforms.dwords)
            return NULL;
      }
      if (cache->derived_cull_dynamic && cache->derived_cull_id == dt->id)
         return NULL;
   }
   if (!t->input || t->input->data.location < VERT_ATTRIB_GENERIC0 ||
       t->input->data.location >= VERT_ATTRIB_GENERIC0 + ctx->elements->count ||
       ctx->elements->formats[t->input->data.location] != PIPE_FORMAT_R32G32B32_FLOAT)
      return NULL;
   unsigned offset = 0;
   for (unsigned j = VERT_ATTRIB_GENERIC0; j < t->input->data.location; j++)
      offset += ctx->elements->attrs[j - VERT_ATTRIB_GENERIC0].dwords * 4;
   const uint64_t want_id = dt ? dt->id : 0;
   bool cull_stale = cache->cull &&
      (cache->cull->offset != offset || cache->cull->index_offset != index_offset ||
       cache->cull->derived_id != want_id || cache->cull->allow_reorder != allow_reorder);
   if (!cull_stale && cache->cull && dt) {
      if (cache->cull->derived_ubo_count != dt->prog.num_ubos) {
         cull_stale = true;
      } else {
         for (unsigned i = 0; i < dt->prog.num_ubos; i++) {
            if (cache->cull->derived_ubo_vals[i] != words[dt->prog.ubo_words[i]]) {
               cull_stale = true;
               if (cache->derived_cull_id == dt->id && ++cache->derived_cull_ubo_changes > 2) {
                  cache->derived_cull_dynamic = true;
                  free(cache->cull);
                  cache->cull = NULL;
                  return NULL;
               }
               break;
            }
         }
      }
   }
   if (cull_stale) {
      free(cache->cull);
      cache->cull = NULL;
   }

   const bool positive = r->front_ccw ^ (r->cull_face == PIPE_FACE_FRONT);
   struct native_cull_mesh *mesh = cache->cull;
   struct native_cull_view *view = NULL;
   struct native_cull_params params;
   bool have_params = false;
   /* Check exact and bounded cached views before polling native_gpu_idle so
    * reusing a resident culled index buffer avoids any syncobj wait ioctl and
    * still saves GPU vertex/tiling work even when the GPU just went idle. */
   if (mesh) {
      for (unsigned k = 0; k < ARRAY_SIZE(mesh->views); k++) {
         struct native_cull_view *existing = &mesh->views[k];
         if (existing->serial && existing->positive == positive && existing->halfz == r->clip_halfz &&
             !memcmp(existing->scale, ctx->viewport.scale, sizeof(existing->scale)) &&
             !memcmp(existing->matrix, m, sizeof(m))) {
            view = existing;
            break;
         }
      }
      if (!view) {
         native_cull_eval_view(mesh, m, ctx->viewport.scale, positive, r->clip_halfz, &params);
         have_params = true;
         if (params.all_outside)
            return NULL;
         if (params.mesh_all_inside) {
            for (unsigned k = 0; k < ARRAY_SIZE(mesh->views); k++) {
               struct native_cull_view *existing = &mesh->views[k];
               if (existing->serial &&
                   native_cull_view_matches_bounded(mesh, existing, &params, positive)) {
                  view = existing;
                  break;
               }
            }
         }
      }
   }
   if (!view) {
      if (native_gpu_idle(screen))
         return NULL;
      if (!mesh) {
         if (dt && cache->derived_cull_id != dt->id) {
            cache->derived_cull_id = dt->id;
            cache->derived_cull_ubo_changes = 0;
            cache->derived_cull_dynamic = false;
         }
         cache->cull = native_cull_mesh_create(cache, offset, index_offset, allow_reorder, dt,
                                               words, ctx->vertex_uniforms.dwords);
         mesh = cache->cull;
         if (!mesh)
            return NULL;
      }
      if (!have_params) {
         native_cull_eval_view(mesh, m, ctx->viewport.scale, positive, r->clip_halfz, &params);
         if (params.all_outside)
            return NULL;
      }
      view = &mesh->views[mesh->next_view++ % ARRAY_SIZE(mesh->views)];
      memcpy(view->matrix, m, sizeof(m));
      memcpy(view->scale, ctx->viewport.scale, sizeof(view->scale));
      view->positive = positive;
      view->halfz = r->clip_halfz;
      view->serial = ++screen->cull_serial;
      native_cull_build_view(mesh, view, count, &params);
   }
   if (!view->kept || view->kept == count ||
       (cache->split.first_count && (!view->first_kept || view->first_kept == view->kept)))
      return NULL;
   return view;
}

static ATTRIBUTE_NOINLINE unsigned
native_upload_packed_cull(struct native_screen *screen, const struct native_cull_view *view,
                          unsigned count, uint64_t *indices, struct pvr_native_index_split *split)
{
   struct native_render *render = &screen->render;
   for (unsigned i = 0; i < ARRAY_SIZE(screen->cull_bos); i++) {
      struct native_cull_bo_entry *entry = &screen->cull_bos[i];
      if (entry->view_serial == view->serial && entry->bo.map) {
         entry->render_serial = render->submit_serial;
         entry->render_slot = (uint8_t)render->next_slot;
         if (split->first_count)
            split->first_count = view->first_kept;
         *indices = entry->bo.address;
         return view->kept;
      }
   }

   struct native_cull_bo_entry *victim = NULL, *oldest_busy = NULL;
   for (unsigned i = 0; i < ARRAY_SIZE(screen->cull_bos); i++) {
      struct native_cull_bo_entry *entry = &screen->cull_bos[i];
      if (!entry->view_serial) {
         victim = entry;
         break;
      }
      if (entry->render_serial >= render->submit_serial)
         continue;
      const struct native_render_slot *slot = &render->slots[entry->render_slot];
      if (entry->render_serial < screen->completed_render_serial ||
          !slot->busy || slot->serial != entry->render_serial) {
         if (!victim || entry->render_serial < victim->render_serial)
            victim = entry;
      } else if (!oldest_busy || entry->render_serial < oldest_busy->render_serial) {
         oldest_busy = entry;
      }
   }
   if (!victim && oldest_busy) {
      struct native_render_slot *slot = &render->slots[oldest_busy->render_slot];
      struct drm_syncobj_wait wait = {
         .handles = (uintptr_t)&slot->fragment_sync, .count_handles = 1, .timeout_nsec = 0,
      };
      if (!pvr_native_ioctl(screen->fd, DRM_IOCTL_SYNCOBJ_WAIT, &wait)) {
         atomic_thread_fence(memory_order_acquire);
         slot->busy = false;
         slot->target = NULL;
         screen->completed_render_serial = MAX2(screen->completed_render_serial, slot->serial + 1);
         victim = oldest_busy;
      }
   }
   if (!victim)
      return count;

   size_t bytes = align((size_t)count * sizeof(uint16_t), page_size);
   if (!victim->bo.map || victim->bo.size < bytes) {
      victim->view_serial = 0;
      if (!native_compute_free_buffer(screen, &victim->bo) ||
          native_create_resource_bo_locked(screen, &victim->bo, bytes, DRM_PVR_BO_ALLOW_CPU_USERSPACE_ACCESS))
         return count;
   }
   memcpy(victim->bo.map, view->indices, view->kept * sizeof(uint16_t));
   victim->view_serial = view->serial;
   victim->render_serial = render->submit_serial;
   victim->render_slot = (uint8_t)render->next_slot;
   if (split->first_count)
      split->first_count = view->first_kept;
   *indices = victim->bo.address;
   return view->kept;
}
#endif
