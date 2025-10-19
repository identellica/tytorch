# Build Optimization Guide

## Overview

TyTorch uses C++ native addons compiled via node-gyp. As the project grows with more C++ files, build times can become a bottleneck. This document explains the build optimizations implemented to keep builds fast.

## Build Performance

### Benchmark Results (47 C++ source files)

- **Full rebuild**: ~16.5 seconds (parallel compilation)
- **Incremental build** (no changes): ~0.65 seconds (25x faster!)
- **Incremental build** (1 file changed): ~2-4 seconds

## Build Scripts

### Primary Commands

```bash
# Incremental build (RECOMMENDED for development)
pnpm build                    # Build native + TypeScript incrementally
pnpm build:native            # Build only native addon incrementally

# Clean rebuild (use when necessary)
pnpm build:native:clean      # Force full rebuild with parallel compilation

# Other commands
pnpm build:ts                # Build only TypeScript
pnpm clean                   # Clean all build artifacts
```

### When to Use Each Command

**Use `pnpm build` (incremental) for:**
- Regular development workflow
- After modifying existing C++ files
- After modifying TypeScript files
- Running tests after code changes
- 95% of the time

**Use `pnpm build:native:clean` (full rebuild) when:**
- Build seems corrupted or broken
- After pulling major changes
- After modifying binding.gyp
- After changing build configuration
- Build errors that don't make sense

## Optimizations Implemented

### 1. Incremental Compilation

**Before:** `node-gyp rebuild` - forces full rebuild every time
**After:** `node-gyp build` - only recompiles changed files

**How it works:**
- node-gyp caches compiled .o files in `build/Release/obj.target/`
- `build` command checks timestamps and only recompiles modified files
- `rebuild` command always cleans and rebuilds everything

**Impact:** 25x faster for unchanged code, 3-5x faster for small changes

### 2. Parallel Compilation

**Flag:** `--jobs max`

**How it works:**
- Compiles multiple C++ files simultaneously
- Uses all available CPU cores (typically 8-16 cores)
- On macOS, passes `--jobs N` to the make command

**Impact:**
- Full rebuild time: ~60s → ~16s (4x faster)
- CPU utilization: ~100% → ~1300% (13 cores working in parallel)

### 3. Build Artifact Caching

**Location:** `build/` directory

**What's cached:**
- Compiled object files (.o) for each source file
- Generated headers and intermediate files
- Final shared library (.node file)

**Important:**
- Never commit the `build/` directory to git (already in .gitignore)
- Run `pnpm clean` if builds seem corrupted
- The .o files are ~4MB each (47 files = ~188MB cached)

## Technical Details

### Build Configuration (binding.gyp)

The build is configured in `binding.gyp`:
- 47 C++ source files (and growing)
- PyTorch libtorch headers and libraries
- C++17 standard with RTTI enabled
- macOS-specific Xcode settings

### Build Process Flow

1. **Configure phase:** node-gyp reads binding.gyp and generates Makefiles
2. **Compile phase:** Each .cpp file is compiled to a .o object file
3. **Link phase:** All .o files are linked together with PyTorch libraries
4. **TypeScript phase:** tsc compiles TypeScript to JavaScript

### Parallel Compilation Details

The `--jobs max` flag:
- Automatically detects CPU core count
- Typically uses N-1 or N cores (leaving one for the system)
- On your Mac: uses ~13-16 cores during compilation
- Each file can be compiled independently (embarrassingly parallel)

## Troubleshooting

### "Error: Cannot find module" after build

**Solution:** Make sure both native and TypeScript are built:
```bash
pnpm build
```

### Build seems slow even with incremental builds

**Check if you're accidentally doing a full rebuild:**
```bash
# ❌ Don't use these for development
pnpm build:native:clean
node-gyp rebuild

# ✅ Use these instead
pnpm build
pnpm build:native
```

### Build errors after pulling changes

**Try a clean rebuild:**
```bash
pnpm clean
pnpm build:native:clean
pnpm test
```

### "gyp ERR!" or linker errors

**Possible causes:**
1. Corrupted build cache → `pnpm clean && pnpm build:native:clean`
2. Missing dependencies → Check PyTorch installation
3. Syntax error in C++ → Fix the error in the source file

## Best Practices for Development

### Recommended Workflow

1. **During development:**
   ```bash
   # Edit C++ or TypeScript files
   pnpm build        # Fast incremental build
   pnpm test         # Run tests
   ```

2. **After adding a new C++ file:**
   ```bash
   # Add to binding.gyp sources array
   pnpm build        # Will detect new file and compile it
   ```

3. **Before committing:**
   ```bash
   pnpm clean
   pnpm build:native:clean
   pnpm test         # Ensure clean build works
   ```

### Performance Tips

1. **Don't run `pnpm clean` unnecessarily** - it forces full rebuild
2. **Use `pnpm build` not `pnpm build:native:clean`** for daily work
3. **Keep `build/` directory** - it contains your cached .o files
4. **Run tests frequently** - with fast incremental builds, you can test often

## Future Optimizations

Potential improvements to explore:

1. **ccache** - Compiler cache that works across clean rebuilds
2. **Precompiled headers** - Cache commonly included headers
3. **Unity builds** - Combine multiple .cpp files to reduce overhead
4. **Distributed builds** - Build on multiple machines (probably overkill)

## Monitoring Build Times

To check your build performance:

```bash
# Time a full rebuild
time pnpm build:native:clean

# Time an incremental build (no changes)
time pnpm build:native

# Time an incremental build (after touching a file)
touch src/native/ops/relu.cpp
time pnpm build:native
```

Expected results:
- Full rebuild: 15-20 seconds
- No changes: < 1 second
- One file change: 2-4 seconds

If your times are significantly worse, something may be wrong with the build configuration.
