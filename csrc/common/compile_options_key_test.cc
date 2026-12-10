/*
 * Copyright 2026 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "csrc/common/compile_options_key.h"

#include <string>

#include "absl/log/absl_check.h"
#include "csrc/common/compilation.h"
#include "csrc/common/compilation_spec.h"
#include "csrc/common/compilation_test_helper.h"
#include "csrc/common/env_vars.h"
#include "csrc/common/fingerprint_utils.h"
#include "csrc/pjrt/pjrt_state.h"
#include "gtest/gtest.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/service/device_assignment.h"

namespace torch_tpu {
namespace {

using testing::ExitedWithCode;

class CompileOptionsKeyTest : public testing::Test {
 protected:
  static void SetUpTestSuite() {
    // This must be done before `MakeCompilerOptions` is called, as the latter
    // depends on the PjRt client.
    PjrtBackend::GetInstance().SetPjRtInitializationOptions(
        {.device_type = "tpu"});
    ABSL_CHECK_OK(PjrtBackend::GetInstance().EnsureInitialized());
  }
};

constexpr FingerprintType kFastCompileDefaultFingerprint =
    2189078016980697903ULL;
constexpr FingerprintType kFastRuntimeDefaultFingerprint =
    9329941333232844971ULL;

[[nodiscard]] CompileOptionsKey GetCompileOptionsKey(
    const CompilationMode mode) {
  return GetCompilationSpec(mode).compile_options_key;
}

TEST_F(CompileOptionsKeyTest, StableFingerprint) {
  {
    const CompileOptionsKey key =
        GetCompileOptionsKey(CompilationMode::kFastCompile);
    EXPECT_EQ(key.key(), kFastCompileDefaultFingerprint)
        << "Fingerprint stability is vital for the compilation cache "
           "correctness. Do not change the expected value to make the test "
           "pass unless the code changes how `xla::CompileOptions` is "
           "fingerprinted.";
  }

  {
    const CompileOptionsKey key =
        GetCompileOptionsKey(CompilationMode::kFastRuntime);
    EXPECT_EQ(key.key(), kFastRuntimeDefaultFingerprint)
        << "Fingerprint stability is vital for the compilation cache "
           "correctness. Do not change the expected value to make the test "
           "pass unless the code changes how `xla::CompileOptions` is "
           "fingerprinted.";
  }
}

TEST_F(CompileOptionsKeyTest,
       DifferentCompilationModesYieldDifferentFingerprints) {
  EXPECT_NE(kFastCompileDefaultFingerprint, kFastRuntimeDefaultFingerprint);
}

TEST_F(CompileOptionsKeyTest, XlaExecutionEffortLevelOverrides) {
  {
    ScopedCompilerOptionOverrides overrides({{"xla_optimization_level", "O3"}});

    const CompileOptionsKey key =
        GetCompileOptionsKey(CompilationMode::kFastCompile);
    EXPECT_NE(key.key(), kFastCompileDefaultFingerprint);
    EXPECT_EQ(key.key(), 11973565918247994135ULL)
        << "Fingerprint stability is vital for the compilation cache "
           "correctness. Do not change the expected value to make the test "
           "pass unless the code changes how `xla::CompileOptions` is "
           "fingerprinted.";
  }

  {
    ScopedCompilerOptionOverrides overrides(
        {{"xla_memory_fitting_level", "O1"}});

    const CompileOptionsKey key =
        GetCompileOptionsKey(CompilationMode::kFastCompile);
    EXPECT_NE(key.key(), kFastCompileDefaultFingerprint);
    EXPECT_EQ(key.key(), 18091969751613646962ULL)
        << "Fingerprint stability is vital for the compilation cache "
           "correctness. Do not change the expected value to make the test "
           "pass unless the code changes how `xla::CompileOptions` is "
           "fingerprinted.";
  }
}

TEST_F(CompileOptionsKeyTest, EnvOptionOverrides) {
  {
    ScopedCompilerOptionOverrides overrides(
        {{"xla_tpu_enable_deduplicated_calls", "DISABLED"}});

    const CompileOptionsKey key =
        GetCompileOptionsKey(CompilationMode::kFastCompile);
    EXPECT_NE(key.key(), kFastCompileDefaultFingerprint);
    EXPECT_EQ(key.key(), 4975028190543792637ULL)
        << "Fingerprint stability is vital for the compilation cache "
           "correctness. Do not change the expected value to make the test "
           "pass unless the code changes how `xla::CompileOptions` is "
           "fingerprinted.";
  }

  {
    ScopedCompilerOptionOverrides overrides(
        {{"xla_jf_program_hbm_alignment_in_kib", "16"}});

    const CompileOptionsKey key =
        GetCompileOptionsKey(CompilationMode::kFastCompile);
    EXPECT_NE(key.key(), kFastCompileDefaultFingerprint);
  }
}

TEST_F(CompileOptionsKeyTest, ThreadLocalContextOverrides) {
  EXPECT_EQ(GetCompileOptionsKey(CompilationMode::kFastCompile).key(),
            kFastCompileDefaultFingerprint);

  {
    ScopedCompilerOptionOverrides overrides({{"xla_optimization_level", "O3"}});

    const CompileOptionsKey key =
        GetCompileOptionsKey(CompilationMode::kFastCompile);
    EXPECT_NE(key.key(), kFastCompileDefaultFingerprint);
    EXPECT_EQ(key.key(), 11973565918247994135ULL)
        << "Fingerprint stability is vital for the compilation cache "
           "correctness. Do not change the expected value to make the test "
           "pass unless the code changes how `xla::CompileOptions` is "
           "fingerprinted.";
  }

  EXPECT_EQ(GetCompileOptionsKey(CompilationMode::kFastCompile).key(),
            kFastCompileDefaultFingerprint);
}

TEST(CompileOptionsKeyDeathTest, LibtpuInitArgsAffectsFingerprint) {
  constexpr FingerprintType kDefaultOptionsFingerprint =
      15154592522507906076ULL;
  constexpr FingerprintType kLibtpuInitArgsFingerprint =
      13352940040894739080ULL;

  xla::CompileOptions options;
  options.executable_build_options.mutable_debug_options();

  EXPECT_EXIT(
      {
        setenv(kLibtpuInitArgsEnvVar, "--xla_tpu_scoped_vmem_limit_kib=1", 1);
        const CompileOptionsKey key = MakeCompileOptionsKey(options);
        ABSL_CHECK_NE(key.key(), kDefaultOptionsFingerprint);
        ABSL_CHECK_EQ(key.key(), kLibtpuInitArgsFingerprint)
            << "Fingerprint stability is vital for the compilation cache "
               "correctness. Do not change the expected value to make the test "
               "pass unless the code changes how `xla::CompileOptions` is "
               "fingerprinted.";
        _exit(0);
      },
      ExitedWithCode(0), "");

  const CompileOptionsKey key = MakeCompileOptionsKey(options);
  EXPECT_EQ(key.key(), kDefaultOptionsFingerprint)
      << "Fingerprint stability is vital for the compilation cache "
         "correctness. Do not change the expected value to make the test "
         "pass unless the code changes how `xla::CompileOptions` is "
         "fingerprinted.";
}

TEST(CompileOptionsKeyDeathTest,
     DiagnosticXlaFlagsAreIgnoredAndCompileFlagsNormalized) {
  constexpr FingerprintType kDefaultOptionsFingerprint =
      15154592522507906076ULL;
  xla::CompileOptions options;
  options.executable_build_options.mutable_debug_options();

  EXPECT_EXIT(
      {
        setenv(kXlaFlagsEnvVar,
               "--xla_dump_to=/tmp/a --xla_dump_hlo_as_text=false "
               "--xla_dump_hlo_as_proto=false",
               1);
        setenv(kLibtpuInitArgsEnvVar, "--xla_jf_dump_to=/tmp/llo", 1);
        const CompileOptionsKey key = MakeCompileOptionsKey(options);
        ABSL_CHECK_EQ(key.key(), kDefaultOptionsFingerprint);
        _exit(0);
      },
      ExitedWithCode(0), "");

  // Reordered LIBTPU_INIT_ARGS with diagnostic dumps yield the same key.
  EXPECT_EXIT(
      {
        setenv(kLibtpuInitArgsEnvVar,
               "--xla_jf_dump_to=/tmp/a --xla_tpu_scoped_vmem_limit_kib=1", 1);
        const CompileOptionsKey key_a = MakeCompileOptionsKey(options);
        ABSL_CHECK_NE(key_a.key(), kDefaultOptionsFingerprint);
        _exit(0);
      },
      ExitedWithCode(0), "");
}

TEST_F(CompileOptionsKeyTest, TupledArgumentsAffectFingerprint) {
  xla::CompileOptions options;
  options.executable_build_options.mutable_debug_options();
  const CompileOptionsKey flat_key = MakeCompileOptionsKey(options);

  options.parameter_is_tupled_arguments = true;

  const CompileOptionsKey key = MakeCompileOptionsKey(options);
  EXPECT_NE(key.key(), flat_key.key());
  EXPECT_EQ(key.key(), 7188732421518920687ULL)
      << "Fingerprint stability is vital for the compilation cache "
         "correctness. Do not change the expected value to make the test pass "
         "unless the code changes how `xla::CompileOptions` is fingerprinted.";
}

TEST_F(CompileOptionsKeyTest, DeviceAssignmentAffectsFingerprint) {
  const auto make_key = [](const xla::DeviceAssignment& da) {
    xla::CompileOptions options;
    options.executable_build_options.mutable_debug_options();
    options.executable_build_options.set_num_replicas(da.replica_count());
    options.executable_build_options.set_num_partitions(da.computation_count());
    options.executable_build_options.set_device_assignment(da);
    return MakeCompileOptionsKey(options);
  };

  xla::DeviceAssignment da_core0(1, 1);
  da_core0(0, 0) = 0;
  xla::DeviceAssignment da_core1(1, 1);
  da_core1(0, 0) = 1;
  xla::DeviceAssignment da_two_cores(1, 2);
  da_two_cores(0, 0) = 0;
  da_two_cores(0, 1) = 1;

  const CompileOptionsKey key_core0 = make_key(da_core0);
  const CompileOptionsKey key_core1 = make_key(da_core1);
  const CompileOptionsKey key_two_cores = make_key(da_two_cores);
  EXPECT_NE(key_core0.key(), key_core1.key());
  EXPECT_NE(key_core0.key(), key_two_cores.key());
  EXPECT_NE(key_core1.key(), key_two_cores.key());
}

}  // namespace
}  // namespace torch_tpu
