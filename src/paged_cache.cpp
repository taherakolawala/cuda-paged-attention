#include <algorithm>
#include <stdexcept>

#include "paged_cache.h"

int PagedCache::physical_page(int b, int logical_page) const {
  if (b < 0 || b >= B ||
      logical_page < 0 || logical_page >= max_pages)
    throw std::out_of_range("Invalid logical page");

  return block_table[(size_t)b * max_pages + logical_page];
}

int PagedCache::allocate_page(int b, int logical_page) {
  int existing = physical_page(b, logical_page);

  if (existing >= 0)
    return existing;

  if (free_pages.empty())
    throw std::runtime_error("KV page pool exhausted");

  int p = free_pages.back();
  free_pages.pop_back();

  block_table[(size_t)b * max_pages + logical_page] = p;

  return p;
}

void PagedCache::release_page(int b, int logical_page) {
  int p = physical_page(b, logical_page);

  if (p < 0)
    return;

  block_table[
      (size_t)b * max_pages + logical_page
  ] = -1;

  free_pages.push_back(p);
}

size_t PagedCache::reserved_bytes() const {
  return (k.size() + v.size()) * sizeof(float);
}

size_t PagedCache::metadata_bytes() const {
  return block_table.size() * sizeof(int);
}

PagedCache pack_paged(const AttentionInputs& in, int page_size) {
  if (page_size <= 0)
    throw std::invalid_argument("Invalid page size");

  PagedCache cache{};

  cache.B = in.B;
  cache.H = in.H;
  cache.D = in.D;
  cache.page_size = page_size;

  cache.max_pages = (in.L_max + page_size - 1) / page_size;

  cache.num_pages = 0;

  for (int b = 0; b < in.B; ++b) {
    cache.num_pages += (in.seq_lens[b] + page_size - 1) / page_size;
  }

  size_t elements = (size_t)cache.num_pages * in.H * in.D * page_size;

  cache.k.resize(elements, 0.0f);
  cache.v.resize(elements, 0.0f);

  cache.block_table.resize((size_t)in.B * cache.max_pages, -1);

  for (int p = 0; p < cache.num_pages; ++p)
    cache.free_pages.push_back(p);

  for (int lp = 0; lp < cache.max_pages; ++lp) {
    for (int b = 0; b < in.B; ++b) {
      if ((size_t)lp * page_size < (size_t)in.seq_lens[b]) {
        cache.allocate_page(b, lp);
      }
    }
  }

  for (int b = 0; b < in.B; ++b) {
    for (int t = 0; t < in.seq_lens[b]; ++t) {

      int logical_page = t / page_size;
      int offset = t % page_size;

      int p = cache.physical_page(b, logical_page);

      for (int h = 0; h < in.H; ++h) {
        size_t bh = (size_t)b * in.H + h;

        for (int d = 0; d < in.D; ++d) {

          size_t src = (bh * in.L_max + t) * in.D + d;

          size_t k_dst = (((size_t)p * in.H + h) * in.D + d) * page_size + offset;

          size_t v_dst = (((size_t)p * in.H + h) * page_size + offset) * in.D + d;

          cache.k[k_dst] = in.k_cache[src];
          cache.v[v_dst] = in.v_cache[src];
        }
      }
    }
  }

  return cache;
}