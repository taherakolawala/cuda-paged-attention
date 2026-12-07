#pragma once

#include <cstddef>
#include <vector>

#include "inputs.h"

struct PagedCache {
  int B;
  int H;
  int D;
  int page_size;
  int max_pages;
  int num_pages;

  std::vector<float> k;
  std::vector<float> v;

  std::vector<int> block_table;
  std::vector<int> free_pages;

  int allocate_page(int b, int logical_page);
  void release_page(int b, int logical_page);

  int physical_page(int b, int logical_page) const;

  size_t reserved_bytes() const;
  size_t metadata_bytes() const;
};

PagedCache pack_paged(const AttentionInputs& in, int page_size);