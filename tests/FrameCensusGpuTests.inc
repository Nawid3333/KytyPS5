  // The frame census reads back what a frame wrote byte for byte (mips, slices, packed formats, a
  // volume that a shader of the frame filled) and names what that shader read.
  void CheckFrameCensus() {
    constexpr const char *name = "FrameCensus";
    constexpr uintptr_t base = 0x0000000206c00000ull;
    constexpr uint64_t size = 0x200000;
    constexpr uint64_t source_address = base + 0x1f0000, filled_address = base + 0x1e0000;
    constexpr auto linear = Prospero::TileMode::kLinear;
    constexpr u32 side = 4;
    // Each of 64 threads stores texel (x, y) of the source plus z * 256 at (x, y, z).
    std::vector<u32> code{
        EncodeVop2(0x1b, 1, InlineU32(3), 0),
        EncodeVop2(0x16, 2, InlineU32(2), 0),
        EncodeVop2(0x1b, 2, InlineU32(3), 2),
        EncodeVop2(0x16, 3, InlineU32(4), 0),
        EncodeMimg0(0x00, 0x1), EncodeMimg1(4, 1),
        EncodeVop2(0x1a, 5, InlineU32(8), 3),
        EncodeVop2(0x1c, 4, Vgpr(5), 4),
        EncodeMimg0(0x08, 0x1, 0, false, 2), EncodeMimg1(4, 1, 2)};
    AppendEnd(&code);
    ShaderMapUserData(reinterpret_cast<uint64_t>(code.data()),
        {.type = Prospero::ShaderBinaryType::kCs,
         .code_size_bytes = static_cast<u32>(code.size() * sizeof(u32))});
    const auto descriptor = [](uint64_t address, Prospero::ImageType type, u32 depth) {
      ShaderTextureResource result{};
      result.fields[0] = static_cast<u32>(address >> 8);
      result.fields[1] = static_cast<u32>(address >> 40) |
                         (static_cast<u32>(Prospero::BufferFormat::k32UInt) << 20) |
                         (((side - 1) & 3) << 30);
      result.fields[2] = ((side - 1) >> 2) | ((side - 1) << 14);
      result.fields[3] = DstSel(4, 5, 6, 7) | (static_cast<u32>(linear) << 20) |
                         (static_cast<u32>(type) << 28);
      result.fields[4] = depth - 1;
      return result;
    };
    EnsureRuntimeContext();
    int64_t physical = -1;
    Require(name, "allocate", LibKernel::Memory::KernelAllocateDirectMemory(
        0, LibKernel::Memory::KernelGetDirectMemorySize(), size, 0x10000, 0, &physical) == 0,
        "census allocation failed");
    void *mapped = reinterpret_cast<void *>(base);
    Require(name, "map", LibKernel::Memory::KernelMapDirectMemory(
        &mapped, size, 0x3, 0x10, physical, 0x10000) == 0 &&
            mapped == reinterpret_cast<void *>(base), "census mapping failed");
    std::memset(mapped, 0, size);
    std::vector<Buffer> uploads;
    std::filesystem::path folder;
    RenderContext context(m_runtime_context);
    context.InitializeGpu(nullptr);
    LibKernel::Memory::InstallGpuResources(&context);
    context.GetGpu().SendCommandSync([&] {
      CommandProcessor processor(context, 0);
      processor.BufferInit();
      context.MapMemory(base, size);
      auto &cache = context.GetTextureCache();
      auto &scheduler = context.GetCommandScheduler();
      TextureCacheTestAccess::SkipFrames(
          cache, FrameCensus::FirstFrame - 1 - TextureCacheTestAccess::GcTick(cache));
      cache.RunGarbageCollector();

      // The texels of every level, packed; layers follow each other within a level.
      struct Written { const char *stage; std::vector<std::vector<u32>> levels; };
      std::vector<Written> images;
      const auto write = [&](const char *stage, uint64_t offset, Prospero::BufferFormat guest,
                             vk::Format format, vk::Extent3D extent, u32 layers,
                             Prospero::TileMode tile, bool volume,
                             std::vector<std::vector<u32>> levels) {
        ImageDesc desc{};
        desc.type = BindingType::Storage;
        desc.info = MakeTilingImage(guest, extent.width, extent.height,
            static_cast<u32>(levels.size()), volume ? extent.depth : layers, tile, 0, volume);
        desc.info.data.address = base + offset;
        desc.info.pixel_format = format;
        desc.view_info.format = format;
        desc.view_info.type = volume ? vk::ImageViewType::e3D : vk::ImageViewType::e2D;
        const auto id = cache.FindImage(desc);
        {
          const FrameCensus::WriterScope scope("CS", images.size() + 1u);
          (void)cache.FindTexture(id, desc);
        }
        std::vector<u32> texels;
        std::vector<vk::BufferImageCopy> copies;
        for (u32 level = 0; level < levels.size(); ++level) {
          vk::BufferImageCopy copy{};
          copy.bufferOffset = texels.size() * sizeof(u32);
          copy.imageSubresource = {vk::ImageAspectFlagBits::eColor, level, 0, layers};
          copy.imageExtent = desc.info.MipExtent(level);
          if (!volume) copy.imageExtent.depth = 1;
          copies.push_back(copy);
          texels.insert(texels.end(), levels[level].begin(), levels[level].end());
        }
        const auto bytes = texels.size() * sizeof(u32);
        uploads.push_back(CreateHostBuffer(name, bytes, vk::BufferUsageFlagBits::eTransferSrc, texels));
        cache.GetImage(id).Upload(copies, uploads.back().buffer, 0, bytes);
        const u32 step = volume ? 1 : (extent.height + FrameCensus::SampledHeight - 1) / FrameCensus::SampledHeight;
        if (step != 1) {
          std::vector<u32> rows;
          for (u32 y = 0; y < extent.height; y += step)
            rows.insert(rows.end(), levels[0].begin() + y * extent.width, levels[0].begin() + (y + 1) * extent.width);
          levels[0] = std::move(rows);
        }
        images.push_back({stage, std::move(levels)});
      };

      // Each mip has the highest of the four texels above; one texel of the third is lost.
      std::vector<std::vector<u32>> pyramid;
      for (u32 level = 0; level < 4; ++level) {
        for (u32 y = 0; y < (32u >> level); ++y) {
          if (y == 0) pyramid.emplace_back();
          for (u32 x = 0; x < (64u >> level); ++x) {
            const u32 last_x = ((x + 1) << level) - 1, last_y = ((y + 1) << level) - 1;
            pyramid.back().push_back(std::bit_cast<u32>(static_cast<float>(1 + last_x + 64 * last_y)));
          }
        }
      }
      pyramid[2][0] = 0;
      write("pyramid", 0, Prospero::BufferFormat::k32Float, vk::Format::eR32Sfloat, {64, 32, 1}, 1,
            Prospero::TileMode::kStandard64KB, false, pyramid);

      std::vector<u32> mask(11 * 7);
      for (u32 i = 0; i < mask.size(); ++i) mask[i] = 0x100000 * (i / 11) + i % 11;
      write("tile mask", 0xc0000, Prospero::BufferFormat::k32UInt, vk::Format::eR32Uint, {11, 7, 1}, 1,
            linear, false, {mask});
      const auto pattern = [](u32 count, u32 seed) {
        std::vector<u32> texels(count);
        for (u32 i = 0; i < count; ++i) texels[i] = (i + seed) * 2654435761u;
        return texels;
      };
      write("11-11-10", 0x80000, Prospero::BufferFormat::k11_11_10Float,
            vk::Format::eB10G11R11UfloatPack32, {37, 19, 1}, 1, linear, false,
            {pattern(37 * 19, 5000)});
      write("10-10-10-2, two layers", 0xa0000, Prospero::BufferFormat::k10_10_10_2UNorm,
            vk::Format::eA2B10G10R10UnormPack32, {24, 24, 1}, 2, linear, false,
            {pattern(24 * 24 * 2, 9000)});

      // Slice z holds z + 1, with a NaN in slice 3, an Inf in slice 4 and two zero rows in slice 8.
      constexpr std::array<u32, 9> half{0x3c00, 0x4000, 0x4200, 0x4400, 0x4500, 0x4600, 0x4700, 0x4800, 0x4880};
      std::vector<std::vector<u32>> fog(2);
      for (u32 z = 0; z < 9; ++z)
        for (u32 i = 0; i < 20 * 12; ++i)
          fog[0].insert(fog[0].end(), 2, z == 8 && i / 20 % 8 == 2 ? 0 : half[z] * 0x10001u);
      fog[0][(3 * 12 * 20 + 45) * 2] = 0x3c007e00;
      fog[0][(4 * 12 * 20 + 46) * 2 + 1] = 0x7c003c00;
      for (u32 z = 0; z < 4; ++z) fog[1].insert(fog[1].end(), 10 * 6 * 2, half[z * 2] * 0x10001u);
      write("volume", 0x100000, Prospero::BufferFormat::k16_16_16_16Float,
            vk::Format::eR16G16B16A16Sfloat, {20, 12, 9}, 1, linear, true, fog);

      write("every third row", 0x140000, Prospero::BufferFormat::k8_8_8_8UNorm, vk::Format::eR8G8B8A8Unorm,
            {64, 400, 1}, 1, linear, false, {pattern(64 * 400, 20000)});

      auto source = MakeTilingImage(Prospero::BufferFormat::k32UInt, side, side, 1, 1, linear, 0, false);
      std::vector<u32> filled(side * side * side);
      for (u32 y = 0; y < side; ++y) {
        std::array<u32, side> row;
        for (u32 x = 0; x < side; ++x) row[x] = 0x51000000u + y * side + x;
        for (u32 i = 0; i < side * side; ++i) filled[(i / side * side + y) * side + i % side] = row[i % side] | (i / side) << 8;
        LibKernel::Memory::WriteBacking(
            source_address + uint64_t{y} * source.mip_layout[0].pitch * sizeof(u32), row.data(), sizeof(row));
      }
      auto &shaders = processor.GetShCtx();
      shaders.SetCsShader({.data_addr = reinterpret_cast<uint64_t>(code.data()),
                           .num_thread_x = 64, .num_thread_y = 1, .num_thread_z = 1,
                           .wave_size = 32, .user_sgpr = 16});
      const auto input = descriptor(source_address, Prospero::ImageType::kColor2D, 1);
      const auto output = descriptor(filled_address, Prospero::ImageType::kColor3D, side);
      for (u32 i = 0; i < 8; ++i) {
        shaders.SetCsUserSgpr(i, input.fields[i]);
        shaders.SetCsUserSgpr(8 + i, output.fields[i]);
      }
      ShaderComputeInputInfo program{};
      const auto hash = context.GetPipelineCache().GetComputeProgram(shaders.GetCs(), program)->info.shader_hash;
      processor.DispatchDirect(1, 1, 1, 0x41u | 1u << Pm4::COMPUTE_DISPATCH_INITIATOR_CS_W32_EN_SHIFT);
      images.push_back({"volume a shader filled", {filled}});

      cache.RunGarbageCollector();
      scheduler.Finish();
      folder = TextureCacheTestAccess::CensusFolder(cache);
      Require(name, "analysis", !folder.empty(), "the capture was not analysed in 10 s");
      // Every level starts at a multiple of 16 bytes and is packed, so its bytes follow each other.
      const auto bytes = TextureCacheTestAccess::CensusBytes(cache).first(0x40000);
      for (const auto &image : images) {
        for (u32 level = 0; level < image.levels.size(); ++level) {
          auto texels = std::as_bytes(std::span{image.levels[level]});
          if (std::string_view(image.stage).ends_with("layers")) texels = texels.first(texels.size() / 2);
          Require(name, image.stage, !std::ranges::search(std::as_bytes(bytes), texels).empty(),
                  "level " + std::to_string(level) + " was not read back as it was written");
        }
      }

      std::ifstream file(folder / "census.txt", std::ios::binary);
      const std::string lines{std::istreambuf_iterator<char>(file), {}};
      char writer[32];
      std::snprintf(writer, sizeof(writer), "CS_%016" PRIx64, static_cast<uint64_t>(hash));
      const std::string shader = writer;
      for (const auto &line : std::vector<std::string>{
               "[FRAME] capture frame=600 images=7 shots=11 left=0 passes=7 ",
               " 64x32 R32Sfloat level=0/4 layers=1 writer=CS_0000000000000001 texels=2048 nan=0 inf=0 zero=0 ",
               " 16x8 R32Sfloat level=2/4 layers=1 writer=CS_0000000000000001 texels=128 nan=0 inf=0 zero=1 ",
               " outside=1 c0=0/",
               " 8x4 R32Sfloat level=3/4 ",
               " 37x19 B10G11R11UfloatPack32 level=0/1 ",
               " 24x24 A2B10G10R10UnormPack32 level=0/1 layers=2 ",
               " 20x12x9 R16G16B16A16Sfloat level=0/2 layers=1 writer=CS_0000000000000005 texels=2160 nan=1 inf=1 zero=40 ",
               " 10x6x4 R16G16B16A16Sfloat level=1/2 layers=1 writer=CS_0000000000000005 texels=240 nan=0 inf=0 zero=0 ",
               " level=0 z=3 nan=1 inf=0 zero=0 ", " level=0 z=4 nan=0 inf=1 zero=0 ",
               " level=0 z=8 nan=0 inf=0 zero=40 zero_rows=0.00/0.00/1.00/0.00/0.00/0.00/0.00/0.00 ",
               " 4x4x4 R32Uint level=0/1 layers=1 writer=" + shader + " texels=64 nan=0 inf=0 zero=0 ",
               " 64x400 R8G8B8A8Unorm level=0/1 layers=1 writer=CS_0000000000000006 texels=2948 ", " step=3 picture=",
               " step=6 " + shader + " passes=1 reads=0x0206df0000:4x4:R32Uint\n"}) {
        Require(name, "lines", lines.find(line) != std::string::npos, "census.txt lacks \"" + line + "\":\n" + lines);
      }
      std::ifstream raw(folder / "texels.txt", std::ios::binary);
      const std::string texels{std::istreambuf_iterator<char>(raw), {}};
      Require(name, "raw texels",
              texels.find(" 11x7 R32Uint level=0/1 layers=1 writer=CS_0000000000000002 order=1\n"
                          "00000000 00000001 00000002 ") != std::string::npos &&
                  texels.find(" 00600009 0060000a\n") != std::string::npos,
              "texels.txt lacks the rows of the tile mask");
      context.UnmapMemory(base, size);
      scheduler.Finish();
    });
    for (auto &upload : uploads) DestroyBuffer(&upload);
    LibKernel::Memory::InstallGpuResources(nullptr);
    context.ShutdownGpu();
    std::error_code error;
    std::filesystem::remove_all(folder, error);
    Require(name, "release", LibKernel::Memory::KernelCheckedReleaseDirectMemory(
        physical, size) == 0, "census allocation release failed");
    std::printf("[gpu]     %-32s ok\n", name);
  }
