/*
 * Copyright 2025 Google LLC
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

#ifndef TORCH_TPU_CSRC_OPS_OP_NAMES_H_
#define TORCH_TPU_CSRC_OPS_OP_NAMES_H_

#include <algorithm>
#include <cstdint>
#include <ostream>
#include <string_view>

#include "csrc/common/fingerprint_utils.h"

namespace torch_tpu {

// Identifies ops implemented by TorchTPU. The numerical values of the enum
// members are unstable and not meaningful, so do not persist them.
enum class OpName {
  kMinOpMinus1,  // For enumerating all OpNames for testing. Not a real op.
  // go/keep-sorted start
  kAbsOut,
  kAcosOut,
  kAcoshOut,
  kAdaptiveAvgPool2d,
  kAdaptiveAvgPool2dBackward,
  kAdaptiveAvgPool2dOut,
  kAdaptiveAvgPool3d,
  kAdaptiveAvgPool3dBackward,
  kAdaptiveAvgPool3dBackwardGradInput,
  kAdaptiveAvgPool3dOut,
  kAdaptiveMaxPool2dOut,
  kAdd,
  kAddOut,
  kAddReluOut,
  kAddReluScalar,
  kAddReluTensor,
  kAddRelu_Scalar,
  kAddRelu_Tensor,
  kAddTensor,
  kAdd_Tensor,
  kAddcdivOut,
  kAddcmulOut,
  kAddmm,
  kAddmmActivationOut,
  kAddmmDtype,
  kAddmmDtypeOut,
  kAddmmOut,
  kAddmvOut,
  kAlias,
  kAllAllOut,
  kAllOut,
  kAmax,
  kAmaxOut,
  kAmin,
  kAminOut,
  kAminmaxOut,
  kAngle,
  kAngleOut,
  kAnyAllOut,
  kAnyOut,
  kAoOffload,
  kAoReload,
  kAoWaitTensor,
  kArangeStartOut,
  kArgMaxOut,
  kArgMinOut,
  kAsStrided,
  kAsStridedInverse,
  kAsinOut,
  kAsinhOut,
  kAssertAsync,
  kAssertAsyncMsg,
  kAtan2Out,
  kAtanOut,
  kAtanhOut,
  kAvgPool1d,
  kAvgPool1dOut,
  kAvgPool2dBackwardGradInput,
  kAvgPool2dOut,
  kAvgPool3dBackwardGradInput,
  kAvgPool3dOut,
  kBaddbmmDtype,
  kBaddbmmDtypeOut,
  kBaddbmmOut,
  kBernoulli,
  kBernoulliOut,
  kBernoulliP,
  kBernoulli_Float,
  kBernoulli_Tensor,
  kBinCount,
  kBinaryCrossEntropy,
  kBinaryCrossEntropyBackward,
  kBinaryCrossEntropyBackwardGradInput,
  kBinaryCrossEntropyOut,
  kBitwiseAnd,
  kBitwiseAndOut,
  kBitwiseAndTensorOut,
  kBitwiseLeftShiftTensorOut,
  kBitwiseNotOut,
  kBitwiseOr,
  kBitwiseOrOut,
  kBitwiseOrTensorOut,
  kBitwiseRightShiftTensorOut,
  kBitwiseXor,
  kBitwiseXorOut,
  kBitwiseXorTensorOut,
  kBmm,
  kBmmDtype,
  kBmmDtypeOut,
  kBmmOut,
  kBucketizeScalar,
  kBucketizeTensor,
  kBucketizeTensorOut,
  kCatOut,
  kCdistBackward,
  kCdistForward,
  kCeilOut,
  kChannelShuffle,
  kChunkCatOut,
  kClampMaxOut,
  kClampMaxTensorOut,
  kClampMinOut,
  kClampMinTensorOut,
  kClampOut,
  kClampTensorOut,
  kClone,
  kCoalesce,
  kCoalesced_,
  kCol2Im,
  kCol2ImOut,
  kCompileMlir,
  kComplexOut,
  kConjPhysicalOut,
  kConstantPadNd,
  kConvertIndicesFromCooToCsrOut,
  kConvertIndicesFromCsrToCooOut,
  kConvolution,
  kConvolutionBackward,
  kConvolutionOut,
  kCopyFrom,
  kCopyFromAndResize,
  kCopySparseToSparse_,
  kCopy_,
  kCosOut,
  kCoshOut,
  kCountNonzeroDimIntList,
  kCrossEntropyLoss,
  kCrossEntropyLossBackward,
  kCtcLoss,
  kCtcLossBackward,
  kCtcLossBackwardTensor,
  kCtcLossPublic,
  kCtcLossPublicTensor,
  kCtcLossTensor,
  kCummaxHelper,
  kCumminHelper,
  kCumprodOut,
  kCumsumOut,
  kCustomKernel,
  kDenseDim,
  kDetach,
  kDetach_,
  kDigammaOut,
  kDimI,
  kDimV,
  kDistributedAllGather,
  kDistributedAllGatherDim,
  kDistributedAllGatherIntoTensor,
  kDistributedAllReduce,
  kDistributedAllToAll,
  kDistributedAllToAllSingle,
  kDistributedBarrier,
  kDistributedBroadcast,
  kDistributedGather,
  kDistributedRecv,
  kDistributedReduceScatter,
  kDistributedReduceScatterDim,
  kDistributedReduceScatterTensor,
  kDistributedReduceScatterTensorCoalesced,
  kDistributedScatter,
  kDistributedSend,
  kDiv,
  kDivOut,
  kDivOutMode,
  kDot,
  kDropout,
  kDynamicArange,
  kDynamicBroadcast,
  kDynamicReshape,
  kDynamicSlice,
  kEfficientZeroTensor,
  kEinsum,
  kEluBackwardGradInput,
  kEluOut,
  kEmbedding,
  kEmbeddingBackward,
  kEmbeddingBag,
  kEmbeddingBagBackward,
  kEmbeddingBagDenseBackward,
  kEmbeddingBagForwardOnly,
  kEmbeddingBagPerSampleWeightsBackward,
  kEmbeddingDenseBackward,
  kEmbeddingOut,
  kEmbeddingRenorm_,
  kEmbeddingSparseBackward,
  kEmpty,
  kEmptyLike,
  kEmptyMemoryFormat,
  kEmptyStrided,
  kEq,
  kEqOut,
  kEqScalarOut,
  kEqTensorOut,
  kEqual,
  kErfInvOut,
  kErfOut,
  kExp2Out,
  kExpM1Out,
  kExpOut,
  kExponential_,
  kEyeMOut,
  kEyeOut,
  kFakeQuantizePerTensorAffineCachemask,
  kFftC2c,
  kFftC2cOut,
  kFftC2r,
  kFftC2rOut,
  kFftFft,
  kFftFftOut,
  kFftIfft,
  kFftIfftOut,
  kFftIrfft,
  kFftIrfftOut,
  kFftR2c,
  kFftR2cOut,
  kFftRfft,
  kFftRfftOut,
  kFill_Scalar,
  kFill_Tensor,
  kFlatten,
  kFlexAttentionBwdDkv,
  kFlexAttentionBwdDq,
  kFlexAttentionFwd,
  kFlip,
  kFloorDivide,
  kFloorDivideOut,
  kFloorDivide_,
  kFloorDivide_Tensor,
  kFloorOut,
  kFmaxOut,
  kFminOut,
  kFmodTensorOut,
  kForceStrides,
  kForeachAbs,
  kForeachAbsCommon,
  kForeachAbs_,
  kForeachAcos,
  kForeachAcos_,
  kForeachAddCommon,
  kForeachAddList,
  kForeachAddScalar,
  kForeachAddScalarList,
  kForeachAddTensor,
  kForeachAdd_List,
  kForeachAdd_Scalar,
  kForeachAdd_ScalarList,
  kForeachAdd_Tensor,
  kForeachAddcdivCommon,
  kForeachAddcdivScalar,
  kForeachAddcdivScalarList,
  kForeachAddcdivTensor,
  kForeachAddcdiv_Scalar,
  kForeachAddcdiv_ScalarList,
  kForeachAddcdiv_Tensor,
  kForeachAddcmulCommon,
  kForeachAddcmulScalar,
  kForeachAddcmulScalarList,
  kForeachAddcmulTensor,
  kForeachAddcmul_Scalar,
  kForeachAddcmul_ScalarList,
  kForeachAddcmul_Tensor,
  kForeachAsin,
  kForeachAsin_,
  kForeachAtan,
  kForeachAtan_,
  kForeachCeil,
  kForeachCeil_,
  kForeachClampMaxList,
  kForeachClampMaxScalar,
  kForeachClampMaxScalarList,
  kForeachClampMax_List,
  kForeachClampMax_Scalar,
  kForeachClampMax_ScalarList,
  kForeachClampMinList,
  kForeachClampMinScalar,
  kForeachClampMinScalarList,
  kForeachClampMin_List,
  kForeachClampMin_Scalar,
  kForeachClampMin_ScalarList,
  kForeachCopy_,
  kForeachCos,
  kForeachCos_,
  kForeachCosh,
  kForeachCosh_,
  kForeachDivCommon,
  kForeachDivList,
  kForeachDivScalar,
  kForeachDivScalarList,
  kForeachDivTensor,
  kForeachDiv_List,
  kForeachDiv_Scalar,
  kForeachDiv_ScalarList,
  kForeachDiv_Tensor,
  kForeachErf,
  kForeachErf_,
  kForeachErfc,
  kForeachErfc_,
  kForeachExp,
  kForeachExp_,
  kForeachExpm1,
  kForeachExpm1_,
  kForeachFloor,
  kForeachFloor_,
  kForeachFrac,
  kForeachFrac_,
  kForeachLerpCommon,
  kForeachLerpList,
  kForeachLerpScalar,
  kForeachLerpScalarList,
  kForeachLerp_List,
  kForeachLerp_Scalar,
  kForeachLerp_ScalarList,
  kForeachLgamma,
  kForeachLgamma_,
  kForeachLog,
  kForeachLog10,
  kForeachLog10_,
  kForeachLog1p,
  kForeachLog1p_,
  kForeachLog2,
  kForeachLog2_,
  kForeachLog_,
  kForeachMax,
  kForeachMaximumList,
  kForeachMaximumScalar,
  kForeachMaximumScalarList,
  kForeachMaximum_List,
  kForeachMaximum_Scalar,
  kForeachMaximum_ScalarList,
  kForeachMinimumList,
  kForeachMinimumScalar,
  kForeachMinimumScalarList,
  kForeachMinimum_List,
  kForeachMinimum_Scalar,
  kForeachMinimum_ScalarList,
  kForeachMulCommon,
  kForeachMulList,
  kForeachMulScalar,
  kForeachMulScalarList,
  kForeachMulTensor,
  kForeachMul_List,
  kForeachMul_Scalar,
  kForeachMul_ScalarList,
  kForeachMul_Tensor,
  kForeachNeg,
  kForeachNeg_,
  kForeachNormScalar,
  kForeachPowList,
  kForeachPowScalar,
  kForeachPowScalarAndTensor,
  kForeachPowScalarList,
  kForeachPow_List,
  kForeachPow_Scalar,
  kForeachPow_ScalarList,
  kForeachReciprocal,
  kForeachReciprocal_,
  kForeachRound,
  kForeachRoundCommon,
  kForeachRound_,
  kForeachRsqrt,
  kForeachRsqrt_,
  kForeachSigmoid,
  kForeachSigmoid_,
  kForeachSign,
  kForeachSign_,
  kForeachSin,
  kForeachSin_,
  kForeachSinh,
  kForeachSinh_,
  kForeachSqrt,
  kForeachSqrt_,
  kForeachSubList,
  kForeachSubScalar,
  kForeachSubScalarList,
  kForeachSub_List,
  kForeachSub_Scalar,
  kForeachSub_ScalarList,
  kForeachTan,
  kForeachTan_,
  kForeachTanh,
  kForeachTanh_,
  kForeachTrunc,
  kForeachTrunc_,
  kForeachZero_,
  kFracOut,
  kFull,
  kFullLike,
  kFusedAdagrad,
  kFusedAdagradFunctional,
  kFusedAdagradFunctionalTensorLr,
  kFusedAdagradTensorLr,
  kFusedAdam,
  kFusedAdamFunctionalTensorLr,
  kFusedAdamTensorLr,
  kFusedAdamw,
  kFusedAdamwFunctional,
  kFusedAdamwFunctionalTensorLr,
  kFusedAdamwTensorLr,
  kFusedDropout,
  kFusedMovingAvgObsFqHelper,
  kFusedRmsNorm,
  kFusedRmsNormBackward,
  kFusedSdpChoice,
  kFusedSgd,
  kFusedSgdFunctional,
  kFusedSgdFunctionalTensorLr,
  kFusedSgdTensorLr,
  kGather,
  kGatherOut,
  kGcdOut,
  kGe,
  kGeOut,
  kGeScalarOut,
  kGeTensorOut,
  kGelu,
  kGeluBackwardGradInput,
  kGeluOut,
  kGeqrf,
  kGeqrfA,
  kGetDimensionSize,
  kGluBackward,
  kGluBackwardGradInput,
  kGluOut,
  kGridSampler2d,
  kGridSampler2dBackward,
  kGridSampler3d,
  kGridSampler3dBackward,
  kGroupedMm,
  kGruInput,
  kGruInputBackward,
  kGruInputForwardCached,
  kGt,
  kGtOut,
  kGtScalarOut,
  kGtTensorOut,
  kHardshrinkBackwardGradInput,
  kHardshrinkOut,
  kHardsigmoidBackwardGradInput,
  kHardsigmoidOut,
  kHardswish,
  kHardswishBackward,
  kHardswishOut,
  kHardswish_,
  kHardtanh,
  kHardtanhBackward,
  kHardtanhBackwardGradInput,
  kHardtanhOut,
  kHardtanh_,
  kHasCompatibleShallowCopyType,
  kHistc,
  kHistcOut,
  kIlshiftScalar,
  kIlshiftTensor,
  kIm2Col,
  kIm2ColOut,
  kIndexAdd,
  kIndexAddOut,
  kIndexCopyOut,
  kIndexFillIntScalar,
  kIndexFillIntTensor,
  kIndexPutImpl_,
  kIndexReduceOut,
  kIndexSelect,
  kIndexSelectOut,
  kIndexTensorOut,
  kIndices,
  kIndicesInternal,
  kIntMm,
  kIntMmOut,
  kIrshiftScalar,
  kIrshiftTensor,
  kIsCoalesced,
  kIsInScalarTensorOut,
  kIsInTensorScalarOut,
  kIsInTensorTensorOut,
  kIsNan,
  kIsNegInfOut,
  kIsPosInfOut,
  kJaggedToPaddedDenseForward,
  kLayerNorm,
  kLcmOut,
  kLdexpOut,
  kLdexpTensor,
  kLdexp_,
  kLe,
  kLeOut,
  kLeScalarOut,
  kLeTensorOut,
  kLeakyReluBackward,
  kLeakyReluOut,
  kLerpScalarOut,
  kLerpTensorOut,
  kLgammaOut,
  kLiftFreshOut,
  kLinalgCholeskyExL,
  kLinalgCrossOut,
  kLinalgEighEigenvalues,
  kLinalgInvExInverse,
  kLinalgLuFactorExOut,
  kLinalgLuOut,
  kLinalgLuSolveOut,
  kLinalgQrOut,
  kLinalgSolveExOut,
  kLinalgSolveTriangular,
  kLinalgSolveTriangularOut,
  kLinalgSvd,
  kLinalgSvdU,
  kLinalgVectorNormOut,
  kLinear,
  kLinearBackward,
  kLinearCrossEntropyBatchChunked,
  kLinearCrossEntropyBatchChunkedNoReduction,
  kLinearOut,
  kLinspaceOut,
  kLocalScalarDense,
  kLog10Out,
  kLog1pOut,
  kLog2Out,
  kLogOut,
  kLogSigmoidBackward,
  kLogSigmoidBackwardGradInput,
  kLogSigmoidForward,
  kLogSigmoidForwardOut,
  kLogSoftmaxBackwardDataOut,
  kLogSoftmaxOut,
  kLogaddexpOut,
  kLogcumsumexp,
  kLogcumsumexpOut,
  kLogicalAndOut,
  kLogicalNotOut,
  kLogicalOrOut,
  kLogicalXorOut,
  kLogit,
  kLogitBackwardGradInput,
  kLogitOut,
  kLogit_,
  kLogspaceOut,
  kLshiftScalar,
  kLshiftTensor,
  kLstmInput,
  kLstmInputBackward,
  kLstmInputForwardCached,
  kLt,
  kLtOut,
  kLtScalarOut,
  kLtTensorOut,
  kLuUnpackOut,
  kMaskedFillScalar,
  kMaskedFillTensor,
  kMaskedFill_Scalar,
  kMaskedFill_Tensor,
  kMaskedScale,
  kMaskedScatter_,
  kMaskedSelect,
  kMaskedSelectOut,
  kMaskedSelectSize,
  kMaskedSoftmax,
  kMaskedSoftmaxBackward,
  kMaskedSoftmaxBackwardOut,
  kMaskedSoftmaxOut,
  kMax,
  kMaxDimMax,
  kMaxPool1d,
  kMaxPool1dBackward,
  kMaxPool2d,
  kMaxPool2dBackward,
  kMaxPool2dWithIndicesBackwardGradInput,
  kMaxPool2dWithIndicesOut,
  kMaxPool3d,
  kMaxPool3dBackward,
  kMaxPool3dWithIndices,
  kMaxPool3dWithIndicesBackward,
  kMaxPool3dWithIndicesBackwardGradInput,
  kMaxPool3dWithIndicesOut,
  kMaxUnaryOut,
  kMaxUnpool2d,
  kMaxUnpool2dOut,
  kMaxUnpool3d,
  kMaxUnpool3dOut,
  kMaximum,
  kMaximumOut,
  kMeanOut,
  kMedian,
  kMedianDimValues,
  kMin,
  kMinDimMin,
  kMinUnaryOut,
  kMinimum,
  kMinimumOut,
  kMmDtype,
  kMmDtypeOut,
  kMmOut,
  kMseLossBackward,
  kMseLossBackwardGradInput,
  kMseLossOut,
  kMul,
  kMulOut,
  kMulTensor,
  kMul_Tensor,
  kMultinomial,
  kMultinomialOut,
  kNanToNumOut,
  kNativeBatchNorm,
  kNativeBatchNormBackward,
  kNativeBatchNormLegit,
  kNativeBatchNormLegitNoStats,
  kNativeBatchNormLegitNoStatsOut,
  kNativeBatchNormLegitOut,
  kNativeBatchNormOut,
  kNativeDropout,
  kNativeDropoutBackward,
  kNativeGroupNormBackward,
  kNativeLayerNorm,
  kNativeLayerNormBackward,
  kNativeMultiHeadAttention,
  kNativeNorm,
  kNativeNormScalarOptDimDtype,
  kNe,
  kNeOut,
  kNeScalarOut,
  kNeTensorOut,
  kNeg,
  kNegOut,
  kNeg_,
  kNestedFromPaddedTensor,
  kNestedGetJaggedDummy,
  kNestedGetLengths,
  kNestedGetMaxSeqlen,
  kNestedGetMinSeqlen,
  kNestedGetOffsets,
  kNestedGetRaggedIdx,
  kNestedGetValues,
  kNestedViewFromJagged,
  kNewFull,
  kNewOnes,
  kNewZeros,
  kNllLoss2dBackward,
  kNllLoss2dBackwardGradInput,
  kNllLoss2dForward,
  kNllLoss2dForwardOut,
  kNllLossBackward,
  kNllLossBackwardGradInput,
  kNllLossForwardOut,
  kNllLossNd,
  kNnz,
  kNonzero,
  kNonzeroOut,
  kNonzeroSize,
  kNonzeroStatic,
  kNonzeroStaticOut,
  kNormDtypeOut,
  kNormOut,
  kNormalFloatTensor,
  kNormalFloatTensorOut,
  kNormalTensorFloat,
  kNormalTensorFloatOut,
  kNormalTensorTensor,
  kNormalTensorTensorOut,
  kNormal_,
  kOnes,
  kOnesLike,
  kPadRealToStatic,
  kPadUninitialized_,
  kPaddedDenseToJaggedForward,
  kPdistBackward,
  kPdistForward,
  kPolarOut,
  kPolygammaOut,
  kPow,
  kPowOut,
  kPowScalarOut,
  kPowTensorScalarOut,
  kPowTensorTensorOut,
  kPreluKernel,
  kPreluKernelBackward,
  kProd,
  kProdDimOut,
  kPut_,
  kQuantizeTensor,
  kQuantizeTensorDual,
  kRaggedAllToAll,
  kRaggedAllToAllOut,
  kRaggedDot,
  kRaggedDotOut,
  kRaggedDotWeightGrad,
  kRandom_,
  kRandom_From,
  kRandom_To,
  kRandpermGeneratorOut,
  kReciprocalOut,
  kRecordStream,
  kReflectionPad1dBackwardGradInput,
  kReflectionPad1dOut,
  kReflectionPad2d,
  kReflectionPad2dBackward,
  kReflectionPad2dBackwardGradInput,
  kReflectionPad2dOut,
  kReflectionPad3dBackwardGradInput,
  kReflectionPad3dOut,
  kRelu,
  kRelu_,
  kRemainder,
  kRemainderOut,
  kRemainderScalarTensor,
  kRemainderTensorOut,
  kRepeat,
  kRepeatInterleaveBackward,
  kRepeatInterleaveSelfInt,
  kRepeatInterleaveSelfTensor,
  kRepeatInterleaveTensor,
  kRepeatInterleaveTensorOut,
  kReplicationPad1dBackwardGradInput,
  kReplicationPad1dOut,
  kReplicationPad2dBackward,
  kReplicationPad2dBackwardGradInput,
  kReplicationPad2dOut,
  kReplicationPad3dBackward,
  kReplicationPad3dBackwardGradInput,
  kReplicationPad3dOut,
  kReshapeAlias,
  kResize_,
  kResolveNegativeIndices,
  kRmsNorm,
  kRngSeed,
  kRngSetOffset,
  kRngSetSeed,
  kRngSetStateComponent,
  kRngStateUpdate,
  kRoll,
  kRound,
  kRoundDecimalsOut,
  kRoundOut,
  kRshiftScalar,
  kRshiftTensor,
  kRsqrtOut,
  kRsub,
  kRsubTensor,
  kScalarTensor,
  kScaledAddmm,
  kScaledAddmmOut,
  kScaledAddmm_,
  kScaledDotProductFlashAttention,
  kScaledDotProductFlashAttentionBackward,
  kScaledDotProductFusedAttentionOverrideable,
  kScaledDotProductFusedAttentionOverrideableBackward,
  kScaledGroupedMm,
  kScaledGroupedMmV2,
  kScaledGroupedMmV2Out,
  kScaledMm,
  kScaledMmOut,
  kScaledMmV2,
  kScaledMmV2Out,
  kScatterAddOut,
  kScatterReduceOut,
  kScatterReduceTwoOut,
  kScatterSrcOut,
  kScatterValueOut,
  kScatterValueReduceOut,
  kSearchsortedScalar,
  kSearchsortedScalarOut,
  kSearchsortedTensor,
  kSearchsortedTensorOut,
  kSegmentReduce,
  kSelectBackward,
  kSelectScatter,
  kSelectScatterOut,
  kSetDimensionLogicalSize,
  kSet_,
  kSet_SourceStorage,
  kSet_SourceStorageOffset,
  kSet_SourceTensor,
  kSgnOut,
  kSigmoidBackwardGradInput,
  kSigmoidOut,
  kSignOut,
  kSignbitOut,
  kSiluBackward,
  kSiluBackwardGradInput,
  kSiluOut,
  kSinOut,
  kSinhOut,
  kSlice,
  kSliceBackward,
  kSliceScatter,
  kSliceScatterOut,
  kSoftmaxBackwardDataOut,
  kSoftmaxOut,
  kSoftplusBackwardGradInput,
  kSoftplusOut,
  kSoftshrinkBackwardGradInput,
  kSoftshrinkOut,
  kSortValuesStable,
  kSparseCooTensorWithDims,
  kSparseCooTensorWithDimsAndTensors,
  kSparseDenseMatmul,
  kSparseDenseMatmulActivationUnstack,
  kSparseDenseMatmulGradWithAdagrad,
  kSparseDenseMatmulGradWithAdam,
  kSparseDenseMatmulGradWithSgd,
  kSparseDenseMatmulGradientStack,
  kSparseDim,
  kSparseGather,
  kSparseGatherBackward,
  kSparseIota,
  kSparseMapRow,
  kSparseResizeAndClear_,
  kSparseResize_,
  kSplitWithSizesCopyOut,
  kSqrtOut,
  kStack,
  kStackOut,
  kStdCorrection,
  kStdCorrectionOut,
  kSub,
  kSubOut,
  kSubTensor,
  kSub_Tensor,
  kSum,
  kSumIntListOut,
  kTake,
  kTakeOut,
  kTanOut,
  kTanhBackwardGradInput,
  kTanhOut,
  kThnnFusedGruCell,
  kThnnFusedGruCellBackward,
  kThnnFusedGruCellOut,
  kThnnFusedLstmCell,
  kThnnFusedLstmCellBackwardImpl,
  kThnnFusedLstmCellOut,
  kThresholdBackwardGradInput,
  kThresholdOut,
  kTo,
  kToCopy,
  kToDense,
  kTopkValues,
  kTorchTpuInternalConstant,
  kTorchTpuInternalDataDependency,
  kTorchTpuInternalInvokeSubgraph,
  kTorchTpuInternalWhileLoop,
  kTorchTpuInternalZeroSize,
  kTorchTpuOptimizationBarrier,
  kTorchTpuStorageAllocate,
  kTpuGruInput,
  kTpuGruInputBackward,
  kTpuGruInputForwardCached,
  kTpuLinearCrossEntropyBatchChunkedNoReductionBackward,
  kTpuLstmInput,
  kTpuLstmInputBackward,
  kTpuLstmInputForwardCached,
  kTransformerEncoderLayerFwd,
  kTrilIndices,
  kTrilOut,
  kTriuOut,
  kTruncOut,
  kUnfold,
  kUnfoldBackward,
  kUniform_,
  kUnique2,
  kUniqueConsecutive,
  kUniqueCountsFromSorted,
  kUniqueDim,
  kUniqueDimConsecutive,
  kUniqueSortAndCount,
  kUniqueValuesFromSorted,
  kUnsqueeze,
  kUnsqueezeCopy,
  kUnsqueezeCopyOut,
  kUnsqueeze_,
  kUntypedStorageResize_,
  kUpsampleBicubic2dAaOut,
  kUpsampleBicubic2dBackwardGradInput,
  kUpsampleBicubic2dOut,
  kUpsampleBilinear2dAaOut,
  kUpsampleBilinear2dBackwardGradInput,
  kUpsampleBilinear2dOut,
  kUpsampleLinear1dBackwardGradInput,
  kUpsampleLinear1dOut,
  kUpsampleNearest1dBackwardGradInput,
  kUpsampleNearest1dOut,
  kUpsampleNearest2dBackwardGradInput,
  kUpsampleNearest2dOut,
  kUpsampleNearest3dBackwardGradInput,
  kUpsampleNearest3dOut,
  kUpsampleNearestExact1dBackwardGradInput,
  kUpsampleNearestExact1dOut,
  kUpsampleNearestExact2dBackwardGradInput,
  kUpsampleNearestExact2dOut,
  kUpsampleNearestExact3dBackwardGradInput,
  kUpsampleNearestExact3dOut,
  kValues,
  kValuesInternal,
  kVar,
  kVarCorrection,
  kVarCorrectionOut,
  kVarMeanCorrection,
  kVarOut,
  kVdot,
  kView,
  kViewAsComplex,
  kViewAsReal,
  kWeightNormInterface,
  kWeightNormInterfaceBackward,
  kWhereSelf,
  kWhereSelfOut,
  kXlogyOutTensor,
  kZero_,
  kZeros,
  kZerosLike,
  // go/keep-sorted end
  kMaxOpPlus1,  // For enumerating all OpNames for testing. Not a real op.
};

// Formats an op name as a human-readable string.
//
// This is `constexpr` and defined in the header (rather than in op_names.cc) so
// that op names can be checked at compile time, e.g. `ImplInternal` in
// tpu_aten_kernels.cc uses `static_assert` to verify that an internal op's name
// starts with `_`. A `constexpr` function must be defined in every translation
// unit that evaluates it at compile time.
[[nodiscard]] constexpr std::string_view
ToString(  // NOLINT(google-readability-function-size)
    OpName op_name) {
  // WARNING: These names are used for computing cache keys, so they must be
  // stable. Changing them may cause key collisions in the persistent cache.
  switch (op_name) {
    case OpName::kMinOpMinus1:
      return "<min_op-1>";
    case OpName::kMaxOpPlus1:
      return "<max_op+1>";
      // go/keep-sorted start
    case OpName::kAbsOut:
      return "abs.out";
    case OpName::kAcosOut:
      return "acos.out";
    case OpName::kAcoshOut:
      return "acosh.out";
    case OpName::kAdaptiveAvgPool2d:
      return "_adaptive_avg_pool2d";
    case OpName::kAdaptiveAvgPool2dBackward:
      return "_adaptive_avg_pool2d_backward";
    case OpName::kAdaptiveAvgPool2dOut:
      return "adaptive_avg_pool2d.out";
    case OpName::kAdaptiveAvgPool3d:
      return "_adaptive_avg_pool3d";
    case OpName::kAdaptiveAvgPool3dBackward:
      return "_adaptive_avg_pool3d_backward";
    case OpName::kAdaptiveAvgPool3dBackwardGradInput:
      return "adaptive_avg_pool3d_backward.grad_input";
    case OpName::kAdaptiveAvgPool3dOut:
      return "adaptive_avg_pool3d.out";
    case OpName::kAdaptiveMaxPool2dOut:
      return "adaptive_max_pool2d.out";
    case OpName::kAdd:
      return "add";
    case OpName::kAddOut:
      return "add.out";
    case OpName::kAddReluOut:
      return "_add_relu.out";
    case OpName::kAddReluScalar:
      return "_add_relu.Scalar";
    case OpName::kAddReluTensor:
      return "_add_relu.Tensor";
    case OpName::kAddRelu_Scalar:
      return "_add_relu_.Scalar";
    case OpName::kAddRelu_Tensor:
      return "_add_relu_.Tensor";
    case OpName::kAddTensor:
      return "add.Tensor";
    case OpName::kAdd_Tensor:
      return "add_.Tensor";
    case OpName::kAddcdivOut:
      return "addcdiv.out";
    case OpName::kAddcmulOut:
      return "addcmul.out";
    case OpName::kAddmm:
      return "addmm";
    case OpName::kAddmmActivationOut:
      return "_addmm_activation.out";
    case OpName::kAddmmDtype:
      return "addmm.dtype";
    case OpName::kAddmmDtypeOut:
      return "addmm.dtype_out";
    case OpName::kAddmmOut:
      return "addmm.out";
    case OpName::kAddmvOut:
      return "addmv.out";
    case OpName::kAlias:
      return "alias";
    case OpName::kAllAllOut:
      return "all.all_out";
    case OpName::kAllOut:
      return "all.out";
    case OpName::kAmax:
      return "amax";
    case OpName::kAmaxOut:
      return "amax.out";
    case OpName::kAmin:
      return "amin";
    case OpName::kAminOut:
      return "amin.out";
    case OpName::kAminmaxOut:
      return "aminmax.out";
    case OpName::kAngle:
      return "angle";
    case OpName::kAngleOut:
      return "angle.out";
    case OpName::kAnyAllOut:
      return "any.all_out";
    case OpName::kAnyOut:
      return "any.out";
    case OpName::kAoOffload:
      return "offload";
    case OpName::kAoReload:
      return "reload";
    case OpName::kAoWaitTensor:
      return "wait_tensor";
    case OpName::kArangeStartOut:
      return "arange.start_out";
    case OpName::kArgMaxOut:
      return "argmax.out";
    case OpName::kArgMinOut:
      return "argmin.out";
    case OpName::kAsStrided:
      return "as_strided";
    case OpName::kAsStridedInverse:
      return "as_strided_inverse";
    case OpName::kAsinOut:
      return "asin.out";
    case OpName::kAsinhOut:
      return "asinh.out";
    case OpName::kAssertAsync:
      return "_assert_async";
    case OpName::kAssertAsyncMsg:
      return "_assert_async.msg";
    case OpName::kAtan2Out:
      return "atan2.out";
    case OpName::kAtanOut:
      return "atan.out";
    case OpName::kAtanhOut:
      return "atanh.out";
    case OpName::kAvgPool1d:
      return "avg_pool1d";
    case OpName::kAvgPool1dOut:
      return "avg_pool1d.out";
    case OpName::kAvgPool2dBackwardGradInput:
      return "avg_pool2d_backward.grad_input";
    case OpName::kAvgPool2dOut:
      return "avg_pool2d.out";
    case OpName::kAvgPool3dBackwardGradInput:
      return "avg_pool3d_backward.grad_input";
    case OpName::kAvgPool3dOut:
      return "avg_pool3d.out";
    case OpName::kBaddbmmDtype:
      return "baddbmm.dtype";
    case OpName::kBaddbmmDtypeOut:
      return "baddbmm.dtype_out";
    case OpName::kBaddbmmOut:
      return "baddbmm.out";
    case OpName::kBernoulli:
      return "bernoulli";
    case OpName::kBernoulliOut:
      return "bernoulli.out";
    case OpName::kBernoulliP:
      return "bernoulli.p";
    case OpName::kBernoulli_Float:
      return "bernoulli_.float";
    case OpName::kBernoulli_Tensor:
      return "bernoulli_.Tensor";
    case OpName::kBinCount:
      return "bincount";
    case OpName::kBinaryCrossEntropy:
      return "binary_cross_entropy";
    case OpName::kBinaryCrossEntropyBackward:
      return "binary_cross_entropy_backward";
    case OpName::kBinaryCrossEntropyBackwardGradInput:
      return "binary_cross_entropy_backward.grad_input";
    case OpName::kBinaryCrossEntropyOut:
      return "binary_cross_entropy.out";
    case OpName::kBitwiseAnd:
      return "bitwise_and";
    case OpName::kBitwiseAndOut:
      return "bitwise_and.out";
    case OpName::kBitwiseAndTensorOut:
      return "bitwise_and.Tensor_out";
    case OpName::kBitwiseLeftShiftTensorOut:
      return "bitwise_left_shift.Tensor_out";
    case OpName::kBitwiseNotOut:
      return "bitwise_not.out";
    case OpName::kBitwiseOr:
      return "bitwise_or";
    case OpName::kBitwiseOrOut:
      return "bitwise_or.out";
    case OpName::kBitwiseOrTensorOut:
      return "bitwise_or.Tensor_out";
    case OpName::kBitwiseRightShiftTensorOut:
      return "bitwise_right_shift.Tensor_out";
    case OpName::kBitwiseXor:
      return "bitwise_xor";
    case OpName::kBitwiseXorOut:
      return "bitwise_xor.out";
    case OpName::kBitwiseXorTensorOut:
      return "bitwise_xor.Tensor_out";
    case OpName::kBmm:
      return "bmm";
    case OpName::kBmmDtype:
      return "bmm.dtype";
    case OpName::kBmmDtypeOut:
      return "bmm.dtype_out";
    case OpName::kBmmOut:
      return "bmm.out";
    case OpName::kBucketizeScalar:
      return "bucketize.Scalar";
    case OpName::kBucketizeTensor:
      return "bucketize.Tensor";
    case OpName::kBucketizeTensorOut:
      return "bucketize.Tensor_out";
    case OpName::kCatOut:
      return "cat.out";
    case OpName::kCdistBackward:
      return "_cdist_backward";
    case OpName::kCdistForward:
      return "_cdist_forward";
    case OpName::kCeilOut:
      return "ceil.out";
    case OpName::kChannelShuffle:
      return "channel_shuffle";
    case OpName::kChunkCatOut:
      return "_chunk_cat.out";
    case OpName::kClampMaxOut:
      return "clamp_max.out";
    case OpName::kClampMaxTensorOut:
      return "clamp_max.Tensor_out";
    case OpName::kClampMinOut:
      return "clamp_min.out";
    case OpName::kClampMinTensorOut:
      return "clamp_min.Tensor_out";
    case OpName::kClampOut:
      return "clamp.out";
    case OpName::kClampTensorOut:
      return "clamp.Tensor_out";
    case OpName::kClone:
      return "clone";
    case OpName::kCoalesce:
      return "_coalesce";
    case OpName::kCoalesced_:
      return "_coalesced_";
    case OpName::kCol2Im:
      return "col2im";
    case OpName::kCol2ImOut:
      return "col2im.out";
    case OpName::kCompileMlir:
      return "compile_mlir";
    case OpName::kComplexOut:
      return "complex.out";
    case OpName::kConjPhysicalOut:
      return "conj_physical.out";
    case OpName::kConstantPadNd:
      return "constant_pad_nd";
    case OpName::kConvertIndicesFromCooToCsrOut:
      return "_convert_indices_from_coo_to_csr.out";
    case OpName::kConvertIndicesFromCsrToCooOut:
      return "_convert_indices_from_csr_to_coo.out";
    case OpName::kConvolution:
      return "convolution";
    case OpName::kConvolutionBackward:
      return "convolution_backward";
    case OpName::kConvolutionOut:
      return "convolution.out";
    case OpName::kCopyFrom:
      return "_copy_from";
    case OpName::kCopyFromAndResize:
      return "_copy_from_and_resize";
    case OpName::kCopySparseToSparse_:
      return "copy_sparse_to_sparse_";
    case OpName::kCopy_:
      return "copy_";
    case OpName::kCosOut:
      return "cos.out";
    case OpName::kCoshOut:
      return "cosh.out";
    case OpName::kCountNonzeroDimIntList:
      return "count_nonzero.dim_IntList";
    case OpName::kCrossEntropyLoss:
      return "cross_entropy_loss";
    case OpName::kCrossEntropyLossBackward:
      return "cross_entropy_loss_backward";
    case OpName::kCtcLoss:
      return "_ctc_loss";
    case OpName::kCtcLossBackward:
      return "_ctc_loss_backward";
    case OpName::kCtcLossBackwardTensor:
      return "_ctc_loss_backward.Tensor";
    case OpName::kCtcLossPublic:
      return "ctc_loss";
    case OpName::kCtcLossPublicTensor:
      return "ctc_loss.Tensor";
    case OpName::kCtcLossTensor:
      return "_ctc_loss.Tensor";
    case OpName::kCummaxHelper:
      return "_cummax_helper";
    case OpName::kCumminHelper:
      return "_cummin_helper";
    case OpName::kCumprodOut:
      return "cumprod.out";
    case OpName::kCumsumOut:
      return "cumsum.out";
    case OpName::kCustomKernel:
      return "custom_kernel";
    case OpName::kDenseDim:
      return "dense_dim";
    case OpName::kDetach:
      return "detach";
    case OpName::kDetach_:
      return "detach_";
    case OpName::kDigammaOut:
      return "digamma.out";
    case OpName::kDimI:
      return "_dimI";
    case OpName::kDimV:
      return "_dimV";
    case OpName::kDistributedAllGather:
      return "distributed.all_gather";
    case OpName::kDistributedAllGatherDim:
      return "_all_gather_dim";
    case OpName::kDistributedAllGatherIntoTensor:
      return "distributed.all_gather_into_tensor";
    case OpName::kDistributedAllReduce:
      return "distributed.all_reduce";
    case OpName::kDistributedAllToAll:
      return "distributed.all_to_all";
    case OpName::kDistributedAllToAllSingle:
      return "distributed.all_to_all_single";
    case OpName::kDistributedBarrier:
      return "distributed.barrier";
    case OpName::kDistributedBroadcast:
      return "distributed.broadcast";
    case OpName::kDistributedGather:
      return "distributed.gather";
    case OpName::kDistributedRecv:
      return "_recv";
    case OpName::kDistributedReduceScatter:
      return "distributed.reduce_scatter";
    case OpName::kDistributedReduceScatterDim:
      return "_reduce_scatter_dim";
    case OpName::kDistributedReduceScatterTensor:
      return "distributed.reduce_scatter_tensor";
    case OpName::kDistributedReduceScatterTensorCoalesced:
      return "distributed.reduce_scatter_tensor_coalesced";
    case OpName::kDistributedScatter:
      return "distributed.scatter";
    case OpName::kDistributedSend:
      return "_send";
    case OpName::kDiv:
      return "div";
    case OpName::kDivOut:
      return "div.out";
    case OpName::kDivOutMode:
      return "div.out_mode";
    case OpName::kDot:
      return "dot";
    case OpName::kDropout:
      return "dropout";
    case OpName::kDynamicArange:
      return "_dynamic_arange";
    case OpName::kDynamicBroadcast:
      return "_dynamic_broadcast";
    case OpName::kDynamicReshape:
      return "_dynamic_reshape";
    case OpName::kDynamicSlice:
      return "_dynamic_slice";
    case OpName::kEfficientZeroTensor:
      return "_efficientzerotensor";
    case OpName::kEinsum:
      return "einsum";
    case OpName::kEluBackwardGradInput:
      return "elu_backward.grad_input";
    case OpName::kEluOut:
      return "elu.out";
    case OpName::kEmbedding:
      return "embedding";
    case OpName::kEmbeddingBackward:
      return "embedding_backward";
    case OpName::kEmbeddingBag:
      return "_embedding_bag";
    case OpName::kEmbeddingBagBackward:
      return "_embedding_bag_backward";
    case OpName::kEmbeddingBagDenseBackward:
      return "_embedding_bag_dense_backward";
    case OpName::kEmbeddingBagForwardOnly:
      return "_embedding_bag_forward_only";
    case OpName::kEmbeddingBagPerSampleWeightsBackward:
      return "_embedding_bag_per_sample_weights_backward";
    case OpName::kEmbeddingDenseBackward:
      return "embedding_dense_backward";
    case OpName::kEmbeddingOut:
      return "embedding.out";
    case OpName::kEmbeddingRenorm_:
      return "embedding_renorm_";
    case OpName::kEmbeddingSparseBackward:
      return "embedding_sparse_backward";
    case OpName::kEmpty:
      return "empty";
    case OpName::kEmptyLike:
      return "empty_like";
    case OpName::kEmptyMemoryFormat:
      return "empty.memory_format";
    case OpName::kEmptyStrided:
      return "empty_strided";
    case OpName::kEq:
      return "eq";
    case OpName::kEqOut:
      return "eq.out";
    case OpName::kEqScalarOut:
      return "eq.Scalar_out";
    case OpName::kEqTensorOut:
      return "eq.Tensor_out";
    case OpName::kEqual:
      return "equal";
    case OpName::kErfInvOut:
      return "erfinv.out";
    case OpName::kErfOut:
      return "erf.out";
    case OpName::kExp2Out:
      return "exp2.out";
    case OpName::kExpM1Out:
      return "expm1.out";
    case OpName::kExpOut:
      return "exp.out";
    case OpName::kExponential_:
      return "exponential_";
    case OpName::kEyeMOut:
      return "eye.m_out";
    case OpName::kEyeOut:
      return "eye.out";
    case OpName::kFakeQuantizePerTensorAffineCachemask:
      return "fake_quantize_per_tensor_affine_cachemask";
    case OpName::kFftC2c:
      return "_fft_c2c";
    case OpName::kFftC2cOut:
      return "_fft_c2c.out";
    case OpName::kFftC2r:
      return "_fft_c2r";
    case OpName::kFftC2rOut:
      return "_fft_c2r.out";
    case OpName::kFftFft:
      return "fft_fft";
    case OpName::kFftFftOut:
      return "fft_fft.out";
    case OpName::kFftIfft:
      return "fft_ifft";
    case OpName::kFftIfftOut:
      return "fft_ifft.out";
    case OpName::kFftIrfft:
      return "fft_irfft";
    case OpName::kFftIrfftOut:
      return "fft_irfft.out";
    case OpName::kFftR2c:
      return "_fft_r2c";
    case OpName::kFftR2cOut:
      return "_fft_r2c.out";
    case OpName::kFftRfft:
      return "fft_rfft";
    case OpName::kFftRfftOut:
      return "fft_rfft.out";
    case OpName::kFill_Scalar:
      return "fill_.Scalar";
    case OpName::kFill_Tensor:
      return "fill_.Tensor";
    case OpName::kFlatten:
      return "flatten";
    case OpName::kFlexAttentionBwdDkv:
      return "_flex_attention_bwd_dkv";
    case OpName::kFlexAttentionBwdDq:
      return "_flex_attention_bwd_dq";
    case OpName::kFlexAttentionFwd:
      return "_flex_attention_fwd";
    case OpName::kFlip:
      return "flip";
    case OpName::kFloorDivide:
      return "floor_divide";
    case OpName::kFloorDivideOut:
      return "floor_divide.out";
    case OpName::kFloorDivide_:
      return "floor_divide_";
    case OpName::kFloorDivide_Tensor:
      return "floor_divide_.Tensor";
    case OpName::kFloorOut:
      return "floor.out";
    case OpName::kFmaxOut:
      return "fmax.out";
    case OpName::kFminOut:
      return "fmin.out";
    case OpName::kFmodTensorOut:
      return "fmod.Tensor_out";
    case OpName::kForceStrides:
      return "force_strides";
    case OpName::kForeachAbs:
      return "_foreach_abs";
    case OpName::kForeachAbsCommon:
      return "_foreach_abs.common";
    case OpName::kForeachAbs_:
      return "_foreach_abs_";
    case OpName::kForeachAcos:
      return "_foreach_acos";
    case OpName::kForeachAcos_:
      return "_foreach_acos_";
    case OpName::kForeachAddCommon:
      return "_foreach_add.common";
    case OpName::kForeachAddList:
      return "_foreach_add.List";
    case OpName::kForeachAddScalar:
      return "_foreach_add.Scalar";
    case OpName::kForeachAddScalarList:
      return "_foreach_add.ScalarList";
    case OpName::kForeachAddTensor:
      return "_foreach_add.Tensor";
    case OpName::kForeachAdd_List:
      return "_foreach_add_.List";
    case OpName::kForeachAdd_Scalar:
      return "_foreach_add_.Scalar";
    case OpName::kForeachAdd_ScalarList:
      return "_foreach_add_.ScalarList";
    case OpName::kForeachAdd_Tensor:
      return "_foreach_add_.Tensor";
    case OpName::kForeachAddcdivCommon:
      return "_foreach_addcdiv.common";
    case OpName::kForeachAddcdivScalar:
      return "_foreach_addcdiv.Scalar";
    case OpName::kForeachAddcdivScalarList:
      return "_foreach_addcdiv.ScalarList";
    case OpName::kForeachAddcdivTensor:
      return "_foreach_addcdiv.Tensor";
    case OpName::kForeachAddcdiv_Scalar:
      return "_foreach_addcdiv_.Scalar";
    case OpName::kForeachAddcdiv_ScalarList:
      return "_foreach_addcdiv_.ScalarList";
    case OpName::kForeachAddcdiv_Tensor:
      return "_foreach_addcdiv_.Tensor";
    case OpName::kForeachAddcmulCommon:
      return "_foreach_addcmul.common";
    case OpName::kForeachAddcmulScalar:
      return "_foreach_addcmul.Scalar";
    case OpName::kForeachAddcmulScalarList:
      return "_foreach_addcmul.ScalarList";
    case OpName::kForeachAddcmulTensor:
      return "_foreach_addcmul.Tensor";
    case OpName::kForeachAddcmul_Scalar:
      return "_foreach_addcmul_.Scalar";
    case OpName::kForeachAddcmul_ScalarList:
      return "_foreach_addcmul_.ScalarList";
    case OpName::kForeachAddcmul_Tensor:
      return "_foreach_addcmul_.Tensor";
    case OpName::kForeachAsin:
      return "_foreach_asin";
    case OpName::kForeachAsin_:
      return "_foreach_asin_";
    case OpName::kForeachAtan:
      return "_foreach_atan";
    case OpName::kForeachAtan_:
      return "_foreach_atan_";
    case OpName::kForeachCeil:
      return "_foreach_ceil";
    case OpName::kForeachCeil_:
      return "_foreach_ceil_";
    case OpName::kForeachClampMaxList:
      return "_foreach_clamp_max.List";
    case OpName::kForeachClampMaxScalar:
      return "_foreach_clamp_max.Scalar";
    case OpName::kForeachClampMaxScalarList:
      return "_foreach_clamp_max.ScalarList";
    case OpName::kForeachClampMax_List:
      return "_foreach_clamp_max_.List";
    case OpName::kForeachClampMax_Scalar:
      return "_foreach_clamp_max_.Scalar";
    case OpName::kForeachClampMax_ScalarList:
      return "_foreach_clamp_max_.ScalarList";
    case OpName::kForeachClampMinList:
      return "_foreach_clamp_min.List";
    case OpName::kForeachClampMinScalar:
      return "_foreach_clamp_min.Scalar";
    case OpName::kForeachClampMinScalarList:
      return "_foreach_clamp_min.ScalarList";
    case OpName::kForeachClampMin_List:
      return "_foreach_clamp_min_.List";
    case OpName::kForeachClampMin_Scalar:
      return "_foreach_clamp_min_.Scalar";
    case OpName::kForeachClampMin_ScalarList:
      return "_foreach_clamp_min_.ScalarList";
    case OpName::kForeachCopy_:
      return "_foreach_copy_";
    case OpName::kForeachCos:
      return "_foreach_cos";
    case OpName::kForeachCos_:
      return "_foreach_cos_";
    case OpName::kForeachCosh:
      return "_foreach_cosh";
    case OpName::kForeachCosh_:
      return "_foreach_cosh_";
    case OpName::kForeachDivCommon:
      return "_foreach_div.common";
    case OpName::kForeachDivList:
      return "_foreach_div.List";
    case OpName::kForeachDivScalar:
      return "_foreach_div.Scalar";
    case OpName::kForeachDivScalarList:
      return "_foreach_div.ScalarList";
    case OpName::kForeachDivTensor:
      return "_foreach_div.Tensor";
    case OpName::kForeachDiv_List:
      return "_foreach_div_.List";
    case OpName::kForeachDiv_Scalar:
      return "_foreach_div_.Scalar";
    case OpName::kForeachDiv_ScalarList:
      return "_foreach_div_.ScalarList";
    case OpName::kForeachDiv_Tensor:
      return "_foreach_div_.Tensor";
    case OpName::kForeachErf:
      return "_foreach_erf";
    case OpName::kForeachErf_:
      return "_foreach_erf_";
    case OpName::kForeachErfc:
      return "_foreach_erfc";
    case OpName::kForeachErfc_:
      return "_foreach_erfc_";
    case OpName::kForeachExp:
      return "_foreach_exp";
    case OpName::kForeachExp_:
      return "_foreach_exp_";
    case OpName::kForeachExpm1:
      return "_foreach_expm1";
    case OpName::kForeachExpm1_:
      return "_foreach_expm1_";
    case OpName::kForeachFloor:
      return "_foreach_floor";
    case OpName::kForeachFloor_:
      return "_foreach_floor_";
    case OpName::kForeachFrac:
      return "_foreach_frac";
    case OpName::kForeachFrac_:
      return "_foreach_frac_";
    case OpName::kForeachLerpCommon:
      return "_foreach_lerp.common";
    case OpName::kForeachLerpList:
      return "_foreach_lerp.List";
    case OpName::kForeachLerpScalar:
      return "_foreach_lerp.Scalar";
    case OpName::kForeachLerpScalarList:
      return "_foreach_lerp.ScalarList";
    case OpName::kForeachLerp_List:
      return "_foreach_lerp_.List";
    case OpName::kForeachLerp_Scalar:
      return "_foreach_lerp_.Scalar";
    case OpName::kForeachLerp_ScalarList:
      return "_foreach_lerp_.ScalarList";
    case OpName::kForeachLgamma:
      return "_foreach_lgamma";
    case OpName::kForeachLgamma_:
      return "_foreach_lgamma_";
    case OpName::kForeachLog10:
      return "_foreach_log10";
    case OpName::kForeachLog10_:
      return "_foreach_log10_";
    case OpName::kForeachLog1p:
      return "_foreach_log1p";
    case OpName::kForeachLog1p_:
      return "_foreach_log1p_";
    case OpName::kForeachLog2:
      return "_foreach_log2";
    case OpName::kForeachLog2_:
      return "_foreach_log2_";
    case OpName::kForeachLog:
      return "_foreach_log";
    case OpName::kForeachLog_:
      return "_foreach_log_";
    case OpName::kForeachMax:
      return "_foreach_max";
    case OpName::kForeachMaximumList:
      return "_foreach_maximum.List";
    case OpName::kForeachMaximumScalar:
      return "_foreach_maximum.Scalar";
    case OpName::kForeachMaximumScalarList:
      return "_foreach_maximum.ScalarList";
    case OpName::kForeachMaximum_List:
      return "_foreach_maximum_.List";
    case OpName::kForeachMaximum_Scalar:
      return "_foreach_maximum_.Scalar";
    case OpName::kForeachMaximum_ScalarList:
      return "_foreach_maximum_.ScalarList";
    case OpName::kForeachMinimumList:
      return "_foreach_minimum.List";
    case OpName::kForeachMinimumScalar:
      return "_foreach_minimum.Scalar";
    case OpName::kForeachMinimumScalarList:
      return "_foreach_minimum.ScalarList";
    case OpName::kForeachMinimum_List:
      return "_foreach_minimum_.List";
    case OpName::kForeachMinimum_Scalar:
      return "_foreach_minimum_.Scalar";
    case OpName::kForeachMinimum_ScalarList:
      return "_foreach_minimum_.ScalarList";
    case OpName::kForeachMulCommon:
      return "_foreach_mul.common";
    case OpName::kForeachMulList:
      return "_foreach_mul.List";
    case OpName::kForeachMulScalar:
      return "_foreach_mul.Scalar";
    case OpName::kForeachMulScalarList:
      return "_foreach_mul.ScalarList";
    case OpName::kForeachMulTensor:
      return "_foreach_mul.Tensor";
    case OpName::kForeachMul_List:
      return "_foreach_mul_.List";
    case OpName::kForeachMul_Scalar:
      return "_foreach_mul_.Scalar";
    case OpName::kForeachMul_ScalarList:
      return "_foreach_mul_.ScalarList";
    case OpName::kForeachMul_Tensor:
      return "_foreach_mul_.Tensor";
    case OpName::kForeachNeg:
      return "_foreach_neg";
    case OpName::kForeachNeg_:
      return "_foreach_neg_";
    case OpName::kForeachNormScalar:
      return "_foreach_norm.Scalar";
    case OpName::kForeachPowList:
      return "_foreach_pow.List";
    case OpName::kForeachPowScalar:
      return "_foreach_pow.Scalar";
    case OpName::kForeachPowScalarAndTensor:
      return "_foreach_pow.ScalarAndTensor";
    case OpName::kForeachPowScalarList:
      return "_foreach_pow.ScalarList";
    case OpName::kForeachPow_List:
      return "_foreach_pow_.List";
    case OpName::kForeachPow_Scalar:
      return "_foreach_pow_.Scalar";
    case OpName::kForeachPow_ScalarList:
      return "_foreach_pow_.ScalarList";
    case OpName::kForeachReciprocal:
      return "_foreach_reciprocal";
    case OpName::kForeachReciprocal_:
      return "_foreach_reciprocal_";
    case OpName::kForeachRound:
      return "_foreach_round";
    case OpName::kForeachRoundCommon:
      return "_foreach_round.common";
    case OpName::kForeachRound_:
      return "_foreach_round_";
    case OpName::kForeachRsqrt:
      return "_foreach_rsqrt";
    case OpName::kForeachRsqrt_:
      return "_foreach_rsqrt_";
    case OpName::kForeachSigmoid:
      return "_foreach_sigmoid";
    case OpName::kForeachSigmoid_:
      return "_foreach_sigmoid_";
    case OpName::kForeachSign:
      return "_foreach_sign";
    case OpName::kForeachSign_:
      return "_foreach_sign_";
    case OpName::kForeachSin:
      return "_foreach_sin";
    case OpName::kForeachSin_:
      return "_foreach_sin_";
    case OpName::kForeachSinh:
      return "_foreach_sinh";
    case OpName::kForeachSinh_:
      return "_foreach_sinh_";
    case OpName::kForeachSqrt:
      return "_foreach_sqrt";
    case OpName::kForeachSqrt_:
      return "_foreach_sqrt_";
    case OpName::kForeachSubList:
      return "_foreach_sub.List";
    case OpName::kForeachSubScalar:
      return "_foreach_sub.Scalar";
    case OpName::kForeachSubScalarList:
      return "_foreach_sub.ScalarList";
    case OpName::kForeachSub_List:
      return "_foreach_sub_.List";
    case OpName::kForeachSub_Scalar:
      return "_foreach_sub_.Scalar";
    case OpName::kForeachSub_ScalarList:
      return "_foreach_sub_.ScalarList";
    case OpName::kForeachTan:
      return "_foreach_tan";
    case OpName::kForeachTan_:
      return "_foreach_tan_";
    case OpName::kForeachTanh:
      return "_foreach_tanh";
    case OpName::kForeachTanh_:
      return "_foreach_tanh_";
    case OpName::kForeachTrunc:
      return "_foreach_trunc";
    case OpName::kForeachTrunc_:
      return "_foreach_trunc_";
    case OpName::kForeachZero_:
      return "_foreach_zero_";
    case OpName::kFracOut:
      return "frac.out";
    case OpName::kFull:
      return "full";
    case OpName::kFullLike:
      return "full_like";
    case OpName::kFusedAdagrad:
      return "_fused_adagrad_";
    case OpName::kFusedAdagradFunctional:
      return "_fused_adagrad";
    case OpName::kFusedAdagradFunctionalTensorLr:
      return "_fused_adagrad.tensor_lr";
    case OpName::kFusedAdagradTensorLr:
      return "_fused_adagrad_.tensor_lr";
    case OpName::kFusedAdam:
      return "_fused_adam_";
    case OpName::kFusedAdamFunctionalTensorLr:
      return "_fused_adam.tensor_lr";
    case OpName::kFusedAdamTensorLr:
      return "_fused_adam_.tensor_lr";
    case OpName::kFusedAdamw:
      return "_fused_adamw_";
    case OpName::kFusedAdamwFunctional:
      return "_fused_adamw";
    case OpName::kFusedAdamwFunctionalTensorLr:
      return "_fused_adamw.tensor_lr";
    case OpName::kFusedAdamwTensorLr:
      return "_fused_adamw_.tensor_lr";
    case OpName::kFusedDropout:
      return "_fused_dropout";
    case OpName::kFusedMovingAvgObsFqHelper:
      return "_fused_moving_avg_obs_fq_helper";
    case OpName::kFusedRmsNorm:
      return "_fused_rms_norm";
    case OpName::kFusedRmsNormBackward:
      return "_fused_rms_norm_backward";
    case OpName::kFusedSdpChoice:
      return "_fused_sdp_choice";
    case OpName::kFusedSgd:
      return "_fused_sgd_";
    case OpName::kFusedSgdFunctional:
      return "_fused_sgd";
    case OpName::kFusedSgdFunctionalTensorLr:
      return "_fused_sgd.tensor_lr";
    case OpName::kFusedSgdTensorLr:
      return "_fused_sgd_.tensor_lr";
    case OpName::kGather:
      return "gather";
    case OpName::kGatherOut:
      return "gather.out";
    case OpName::kGcdOut:
      return "gcd.out";
    case OpName::kGe:
      return "ge";
    case OpName::kGeOut:
      return "ge.out";
    case OpName::kGeScalarOut:
      return "ge.Scalar_out";
    case OpName::kGeTensorOut:
      return "ge.Tensor_out";
    case OpName::kGelu:
      return "gelu";
    case OpName::kGeluBackwardGradInput:
      return "gelu_backward.grad_input";
    case OpName::kGeluOut:
      return "gelu.out";
    case OpName::kGeqrf:
      return "geqrf";
    case OpName::kGeqrfA:
      return "geqrf.a";
    case OpName::kGetDimensionSize:
      return "get_dimension_size";
    case OpName::kGluBackward:
      return "glu_backward";
    case OpName::kGluBackwardGradInput:
      return "glu_backward.grad_input";
    case OpName::kGluOut:
      return "glu.out";
    case OpName::kGridSampler2d:
      return "grid_sampler_2d";
    case OpName::kGridSampler2dBackward:
      return "grid_sampler_2d_backward";
    case OpName::kGridSampler3d:
      return "grid_sampler_3d";
    case OpName::kGridSampler3dBackward:
      return "grid_sampler_3d_backward";
    case OpName::kGroupedMm:
      return "_grouped_mm";
    case OpName::kGruInput:
      return "gru.input";
    case OpName::kGruInputBackward:
      return "gru_input_backward";
    case OpName::kGruInputForwardCached:
      return "gru_input_forward_cached";
    case OpName::kGt:
      return "gt";
    case OpName::kGtOut:
      return "gt.out";
    case OpName::kGtScalarOut:
      return "gt.Scalar_out";
    case OpName::kGtTensorOut:
      return "gt.Tensor_out";
    case OpName::kHardshrinkBackwardGradInput:
      return "hardshrink_backward.grad_input";
    case OpName::kHardshrinkOut:
      return "hardshrink.out";
    case OpName::kHardsigmoidBackwardGradInput:
      return "hardsigmoid_backward.grad_input";
    case OpName::kHardsigmoidOut:
      return "hardsigmoid.out";
    case OpName::kHardswish:
      return "hardswish";
    case OpName::kHardswishBackward:
      return "hardswish_backward";
    case OpName::kHardswishOut:
      return "hardswish.out";
    case OpName::kHardswish_:
      return "hardswish_";
    case OpName::kHardtanh:
      return "hardtanh";
    case OpName::kHardtanhBackward:
      return "hardtanh_backward";
    case OpName::kHardtanhBackwardGradInput:
      return "hardtanh_backward.grad_input";
    case OpName::kHardtanhOut:
      return "hardtanh.out";
    case OpName::kHardtanh_:
      return "hardtanh_";
    case OpName::kHasCompatibleShallowCopyType:
      return "_has_compatible_shallow_copy_type";
    case OpName::kHistc:
      return "histc";
    case OpName::kHistcOut:
      return "histc.out";
    case OpName::kIlshiftScalar:
      return "__ilshift__.Scalar";
    case OpName::kIlshiftTensor:
      return "__ilshift__.Tensor";
    case OpName::kIm2Col:
      return "im2col";
    case OpName::kIm2ColOut:
      return "im2col.out";
    case OpName::kIndexAdd:
      return "index_add";
    case OpName::kIndexAddOut:
      return "index_add.out";
    case OpName::kIndexCopyOut:
      return "index_copy.out";
    case OpName::kIndexFillIntScalar:
      return "index_fill_.int_Scalar";
    case OpName::kIndexFillIntTensor:
      return "index_fill_.int_Tensor";
    case OpName::kIndexPutImpl_:
      return "_index_put_impl_";
    case OpName::kIndexReduceOut:
      return "index_reduce.out";
    case OpName::kIndexSelect:
      return "index_select";
    case OpName::kIndexSelectOut:
      return "index_select.out";
    case OpName::kIndexTensorOut:
      return "index.Tensor_out";
    case OpName::kIndices:
      return "indices";
    case OpName::kIndicesInternal:
      return "_indices";
    case OpName::kIntMm:
      return "_int_mm";
    case OpName::kIntMmOut:
      return "_int_mm.out";
    case OpName::kIrshiftScalar:
      return "__irshift__.Scalar";
    case OpName::kIrshiftTensor:
      return "__irshift__.Tensor";
    case OpName::kIsCoalesced:
      return "is_coalesced";
    case OpName::kIsInScalarTensorOut:
      return "isin.Scalar_Tensor_out";
    case OpName::kIsInTensorScalarOut:
      return "isin.Tensor_Scalar_out";
    case OpName::kIsInTensorTensorOut:
      return "isin.Tensor_Tensor_out";
    case OpName::kIsNan:
      return "isnan";
    case OpName::kIsNegInfOut:
      return "isneginf.out";
    case OpName::kIsPosInfOut:
      return "isposinf.out";
    case OpName::kJaggedToPaddedDenseForward:
      return "_jagged_to_padded_dense_forward";
    case OpName::kLayerNorm:
      return "layer_norm";
    case OpName::kLcmOut:
      return "lcm.out";
    case OpName::kLdexpOut:
      return "ldexp.out";
    case OpName::kLdexpTensor:
      return "ldexp.Tensor";
    case OpName::kLdexp_:
      return "ldexp_";
    case OpName::kLe:
      return "le";
    case OpName::kLeOut:
      return "le.out";
    case OpName::kLeScalarOut:
      return "le.Scalar_out";
    case OpName::kLeTensorOut:
      return "le.Tensor_out";
    case OpName::kLeakyReluBackward:
      return "leaky_relu_backward.grad_input";
    case OpName::kLeakyReluOut:
      return "leaky_relu.out";
    case OpName::kLerpScalarOut:
      return "lerp.Scalar_out";
    case OpName::kLerpTensorOut:
      return "lerp.Tensor_out";
    case OpName::kLgammaOut:
      return "lgamma.out";
    case OpName::kLiftFreshOut:
      return "liftfresh.out";
    case OpName::kLinalgCholeskyExL:
      return "linalg_cholesky_ex.L";
    case OpName::kLinalgCrossOut:
      return "linalg_cross.out";
    case OpName::kLinalgEighEigenvalues:
      return "_linalg_eigh.eigenvalues";
    case OpName::kLinalgInvExInverse:
      return "linalg_inv_ex.inverse";
    case OpName::kLinalgLuFactorExOut:
      return "linalg_lu_factor_ex.out";
    case OpName::kLinalgLuOut:
      return "linalg_lu.out";
    case OpName::kLinalgLuSolveOut:
      return "linalg_lu_solve.out";
    case OpName::kLinalgQrOut:
      return "linalg_qr.out";
    case OpName::kLinalgSolveExOut:
      return "_linalg_solve_ex.result";
    case OpName::kLinalgSolveTriangular:
      return "linalg_solve_triangular";
    case OpName::kLinalgSolveTriangularOut:
      return "linalg_solve_triangular.out";
    case OpName::kLinalgSvd:
      return "_linalg_svd";
    case OpName::kLinalgSvdU:
      return "_linalg_svd.U";
    case OpName::kLinalgVectorNormOut:
      return "linalg_vector_norm.out";
    case OpName::kLinear:
      return "linear";
    case OpName::kLinearBackward:
      return "linear_backward";
    case OpName::kLinearCrossEntropyBatchChunked:
      return "_linear_cross_entropy_batch_chunked";
    case OpName::kLinearCrossEntropyBatchChunkedNoReduction:
      return "_linear_cross_entropy_batch_chunked_no_reduction";
    case OpName::kLinearOut:
      return "linear.out";
    case OpName::kLinspaceOut:
      return "linspace.out";
    case OpName::kLocalScalarDense:
      return "_local_scalar_dense";
    case OpName::kLog10Out:
      return "log10.out";
    case OpName::kLog1pOut:
      return "log1p.out";
    case OpName::kLog2Out:
      return "log2.out";
    case OpName::kLogOut:
      return "log.out";
    case OpName::kLogSigmoidBackward:
      return "log_sigmoid_backward";
    case OpName::kLogSigmoidBackwardGradInput:
      return "log_sigmoid_backward.grad_input";
    case OpName::kLogSigmoidForward:
      return "log_sigmoid_forward";
    case OpName::kLogSigmoidForwardOut:
      return "log_sigmoid_forward.output";
    case OpName::kLogSoftmaxBackwardDataOut:
      return "_log_softmax_backward_data.out";
    case OpName::kLogSoftmaxOut:
      return "_log_softmax.out";
    case OpName::kLogaddexpOut:
      return "logaddexp.out";
    case OpName::kLogcumsumexp:
      return "_logcumsumexp";
    case OpName::kLogcumsumexpOut:
      return "_logcumsumexp.out";
    case OpName::kLogicalAndOut:
      return "logical_and.out";
    case OpName::kLogicalNotOut:
      return "logical_not.out";
    case OpName::kLogicalOrOut:
      return "logical_or.out";
    case OpName::kLogicalXorOut:
      return "logical_xor.out";
    case OpName::kLogit:
      return "logit";
    case OpName::kLogitBackwardGradInput:
      return "logit_backward.grad_input";
    case OpName::kLogitOut:
      return "logit.out";
    case OpName::kLogit_:
      return "logit_";
    case OpName::kLogspaceOut:
      return "logspace.out";
    case OpName::kLshiftScalar:
      return "__lshift__.Scalar";
    case OpName::kLshiftTensor:
      return "__lshift__.Tensor";
    case OpName::kLstmInput:
      return "lstm.input";
    case OpName::kLstmInputBackward:
      return "lstm.input_backward";
    case OpName::kLstmInputForwardCached:
      return "lstm.input_forward_cached";
    case OpName::kLt:
      return "lt";
    case OpName::kLtOut:
      return "lt.out";
    case OpName::kLtScalarOut:
      return "lt.Scalar_out";
    case OpName::kLtTensorOut:
      return "lt.Tensor_out";
    case OpName::kLuUnpackOut:
      return "lu_unpack.out";
    case OpName::kMaskedFillScalar:
      return "masked_fill.Scalar";
    case OpName::kMaskedFillTensor:
      return "masked_fill.Tensor";
    case OpName::kMaskedFill_Scalar:
      return "masked_fill_.Scalar";
    case OpName::kMaskedFill_Tensor:
      return "masked_fill_.Tensor";
    case OpName::kMaskedScale:
      return "_masked_scale";
    case OpName::kMaskedScatter_:
      return "masked_scatter_";
    case OpName::kMaskedSelect:
      return "masked_select";
    case OpName::kMaskedSelectOut:
      return "masked_select.out";
    case OpName::kMaskedSelectSize:
      return "masked_select_size";
    case OpName::kMaskedSoftmax:
      return "_masked_softmax";
    case OpName::kMaskedSoftmaxBackward:
      return "_masked_softmax_backward";
    case OpName::kMaskedSoftmaxBackwardOut:
      return "_masked_softmax_backward.out";
    case OpName::kMaskedSoftmaxOut:
      return "_masked_softmax.out";
    case OpName::kMax:
      return "max";
    case OpName::kMaxDimMax:
      return "max.dim_max";
    case OpName::kMaxPool1d:
      return "_max_pool1d";
    case OpName::kMaxPool1dBackward:
      return "_max_pool1d_backward";
    case OpName::kMaxPool2d:
      return "_max_pool2d";
    case OpName::kMaxPool2dBackward:
      return "_max_pool2d_backward";
    case OpName::kMaxPool2dWithIndicesBackwardGradInput:
      return "max_pool2d_with_indices_backward.grad_input";
    case OpName::kMaxPool2dWithIndicesOut:
      return "max_pool2d_with_indices.out";
    case OpName::kMaxPool3d:
      return "_max_pool3d";
    case OpName::kMaxPool3dBackward:
      return "_max_pool3d_backward";
    case OpName::kMaxPool3dWithIndices:
      return "max_pool3d_with_indices";
    case OpName::kMaxPool3dWithIndicesBackward:
      return "max_pool3d_with_indices_backward";
    case OpName::kMaxPool3dWithIndicesBackwardGradInput:
      return "max_pool3d_with_indices_backward.grad_input";
    case OpName::kMaxPool3dWithIndicesOut:
      return "max_pool3d_with_indices.out";
    case OpName::kMaxUnaryOut:
      return "max.unary_out";
    case OpName::kMaxUnpool2d:
      return "max_unpool2d";
    case OpName::kMaxUnpool2dOut:
      return "max_unpool2d.out";
    case OpName::kMaxUnpool3d:
      return "max_unpool3d";
    case OpName::kMaxUnpool3dOut:
      return "max_unpool3d.out";
    case OpName::kMaximum:
      return "maximum";
    case OpName::kMaximumOut:
      return "maximum.out";
    case OpName::kMeanOut:
      return "mean.out";
    case OpName::kMedian:
      return "median";
    case OpName::kMedianDimValues:
      return "median.dim_values";
    case OpName::kMin:
      return "min";
    case OpName::kMinDimMin:
      return "min.dim_min";
    case OpName::kMinUnaryOut:
      return "min.unary_out";
    case OpName::kMinimum:
      return "minimum";
    case OpName::kMinimumOut:
      return "minimum.out";
    case OpName::kMmDtype:
      return "mm.dtype";
    case OpName::kMmDtypeOut:
      return "mm.dtype_out";
    case OpName::kMmOut:
      return "mm.out";
    case OpName::kMseLossBackward:
      return "mse_loss_backward";
    case OpName::kMseLossBackwardGradInput:
      return "mse_loss_backward.grad_input";
    case OpName::kMseLossOut:
      return "mse_loss.out";
    case OpName::kMul:
      return "mul";
    case OpName::kMulOut:
      return "mul.out";
    case OpName::kMulTensor:
      return "mul.Tensor";
    case OpName::kMul_Tensor:
      return "mul_.Tensor";
    case OpName::kMultinomial:
      return "multinomial";
    case OpName::kMultinomialOut:
      return "multinomial.out";
    case OpName::kNanToNumOut:
      return "nan_to_num.out";
    case OpName::kNativeBatchNorm:
      return "native_batch_norm";
    case OpName::kNativeBatchNormBackward:
      return "native_batch_norm_backward";
    case OpName::kNativeBatchNormLegit:
      return "_native_batch_norm_legit";
    case OpName::kNativeBatchNormLegitNoStats:
      return "_native_batch_norm_legit.no_stats";
    case OpName::kNativeBatchNormLegitNoStatsOut:
      return "_native_batch_norm_legit.no_stats_out";
    case OpName::kNativeBatchNormLegitOut:
      return "_native_batch_norm_legit.out";
    case OpName::kNativeBatchNormOut:
      return "native_batch_norm.out";
    case OpName::kNativeDropout:
      return "native_dropout";
    case OpName::kNativeDropoutBackward:
      return "native_dropout_backward";
    case OpName::kNativeGroupNormBackward:
      return "native_group_norm_backward";
    case OpName::kNativeLayerNorm:
      return "native_layer_norm";
    case OpName::kNativeLayerNormBackward:
      return "native_layer_norm_backward";
    case OpName::kNativeMultiHeadAttention:
      return "_native_multi_head_attention";
    case OpName::kNativeNorm:
      return "native_norm";
    case OpName::kNativeNormScalarOptDimDtype:
      return "native_norm.ScalarOpt_dim_dtype";
    case OpName::kNe:
      return "ne";
    case OpName::kNeOut:
      return "ne.out";
    case OpName::kNeScalarOut:
      return "ne.Scalar_out";
    case OpName::kNeTensorOut:
      return "ne.Tensor_out";
    case OpName::kNeg:
      return "neg";
    case OpName::kNegOut:
      return "neg.out";
    case OpName::kNeg_:
      return "neg_";
    case OpName::kNestedFromPaddedTensor:
      return "_nested_from_padded_tensor";
    case OpName::kNestedGetJaggedDummy:
      return "_nested_get_jagged_dummy";
    case OpName::kNestedGetLengths:
      return "_nested_get_lengths";
    case OpName::kNestedGetMaxSeqlen:
      return "_nested_get_max_seqlen";
    case OpName::kNestedGetMinSeqlen:
      return "_nested_get_min_seqlen";
    case OpName::kNestedGetOffsets:
      return "_nested_get_offsets";
    case OpName::kNestedGetRaggedIdx:
      return "_nested_get_ragged_idx";
    case OpName::kNestedGetValues:
      return "_nested_get_values";
    case OpName::kNestedViewFromJagged:
      return "_nested_view_from_jagged";
    case OpName::kNewFull:
      return "new_full";
    case OpName::kNewOnes:
      return "new_ones";
    case OpName::kNewZeros:
      return "new_zeros";
    case OpName::kNllLoss2dBackward:
      return "nll_loss2d_backward";
    case OpName::kNllLoss2dBackwardGradInput:
      return "nll_loss2d_backward.grad_input";
    case OpName::kNllLoss2dForward:
      return "nll_loss2d_forward";
    case OpName::kNllLoss2dForwardOut:
      return "nll_loss2d_forward.output";
    case OpName::kNllLossBackward:
      return "nll_loss_backward";
    case OpName::kNllLossBackwardGradInput:
      return "nll_loss_backward.grad_input";
    case OpName::kNllLossForwardOut:
      return "nll_loss_forward.output";
    case OpName::kNllLossNd:
      return "nll_loss_nd";
    case OpName::kNnz:
      return "_nnz";
    case OpName::kNonzero:
      return "nonzero";
    case OpName::kNonzeroOut:
      return "nonzero.out";
    case OpName::kNonzeroSize:
      return "nonzero_size";
    case OpName::kNonzeroStatic:
      return "nonzero_static";
    case OpName::kNonzeroStaticOut:
      return "nonzero_static.out";
    case OpName::kNormDtypeOut:
      return "norm.dtype_out";
    case OpName::kNormOut:
      return "norm.out";
    case OpName::kNormalFloatTensor:
      return "normal.float_Tensor";
    case OpName::kNormalFloatTensorOut:
      return "normal.float_Tensor_out";
    case OpName::kNormalTensorFloat:
      return "normal.Tensor_float";
    case OpName::kNormalTensorFloatOut:
      return "normal.Tensor_float_out";
    case OpName::kNormalTensorTensor:
      return "normal.Tensor_Tensor";
    case OpName::kNormalTensorTensorOut:
      return "normal.Tensor_Tensor_out";
    case OpName::kNormal_:
      return "normal_";
    case OpName::kOnes:
      return "ones";
    case OpName::kOnesLike:
      return "ones_like";
    case OpName::kPadRealToStatic:
      return "_pad_real_to_static";
    case OpName::kPadUninitialized_:
      return "pad_uninitialized_";
    case OpName::kPaddedDenseToJaggedForward:
      return "_padded_dense_to_jagged_forward";
    case OpName::kPdistBackward:
      return "_pdist_backward";
    case OpName::kPdistForward:
      return "_pdist_forward";
    case OpName::kPolarOut:
      return "polar.out";
    case OpName::kPolygammaOut:
      return "polygamma.out";
    case OpName::kPow:
      return "pow";
    case OpName::kPowOut:
      return "pow.out";
    case OpName::kPowScalarOut:
      return "pow.Scalar_out";
    case OpName::kPowTensorScalarOut:
      return "pow.Tensor_Scalar_out";
    case OpName::kPowTensorTensorOut:
      return "pow.Tensor_Tensor_out";
    case OpName::kPreluKernel:
      return "_prelu_kernel";
    case OpName::kPreluKernelBackward:
      return "_prelu_kernel_backward";
    case OpName::kProd:
      return "prod";
    case OpName::kProdDimOut:
      return "prod.int_out";
    case OpName::kPut_:
      return "put_";
    case OpName::kQuantizeTensor:
      return "_quantize_tensor";
    case OpName::kQuantizeTensorDual:
      return "_quantize_tensor_dual";
    case OpName::kRaggedAllToAll:
      return "_ragged_all_to_all";
    case OpName::kRaggedAllToAllOut:
      return "_ragged_all_to_all.out";
    case OpName::kRaggedDot:
      return "_ragged_dot";
    case OpName::kRaggedDotOut:
      return "_ragged_dot.out";
    case OpName::kRaggedDotWeightGrad:
      return "_ragged_dot_weight_grad";
    case OpName::kRandom_:
      return "random_";
    case OpName::kRandom_From:
      return "random_.from";
    case OpName::kRandom_To:
      return "random_.to";
    case OpName::kRandpermGeneratorOut:
      return "randperm.generator_out";
    case OpName::kReciprocalOut:
      return "reciprocal.out";
    case OpName::kRecordStream:
      return "record_stream";
    case OpName::kReflectionPad1dBackwardGradInput:
      return "reflection_pad1d_backward.grad_input";
    case OpName::kReflectionPad1dOut:
      return "reflection_pad1d.out";
    case OpName::kReflectionPad2d:
      return "reflection_pad2d";
    case OpName::kReflectionPad2dBackward:
      return "reflection_pad2d_backward";
    case OpName::kReflectionPad2dBackwardGradInput:
      return "reflection_pad2d_backward.grad_input";
    case OpName::kReflectionPad2dOut:
      return "reflection_pad2d.out";
    case OpName::kReflectionPad3dBackwardGradInput:
      return "reflection_pad3d_backward.grad_input";
    case OpName::kReflectionPad3dOut:
      return "reflection_pad3d.out";
    case OpName::kRelu:
      return "relu";
    case OpName::kRelu_:
      return "relu_";
    case OpName::kRemainder:
      return "remainder";
    case OpName::kRemainderOut:
      return "remainder.out";
    case OpName::kRemainderScalarTensor:
      return "remainder.Scalar_Tensor";
    case OpName::kRemainderTensorOut:
      return "remainder.Tensor_out";
    case OpName::kRepeat:
      return "repeat";
    case OpName::kRepeatInterleaveBackward:
      return "repeat_interleave_backward";
    case OpName::kRepeatInterleaveSelfInt:
      return "repeat_interleave.self_int";
    case OpName::kRepeatInterleaveSelfTensor:
      return "repeat_interleave.self_Tensor";
    case OpName::kRepeatInterleaveTensor:
      return "repeat_interleave.Tensor";
    case OpName::kRepeatInterleaveTensorOut:
      return "repeat_interleave.Tensor_out";
    case OpName::kReplicationPad1dBackwardGradInput:
      return "replication_pad1d_backward.grad_input";
    case OpName::kReplicationPad1dOut:
      return "replication_pad1d.out";
    case OpName::kReplicationPad2dBackward:
      return "replication_pad2d_backward";
    case OpName::kReplicationPad2dBackwardGradInput:
      return "replication_pad2d_backward.grad_input";
    case OpName::kReplicationPad2dOut:
      return "replication_pad2d.out";
    case OpName::kReplicationPad3dBackward:
      return "replication_pad3d_backward";
    case OpName::kReplicationPad3dBackwardGradInput:
      return "replication_pad3d_backward.grad_input";
    case OpName::kReplicationPad3dOut:
      return "replication_pad3d.out";
    case OpName::kReshapeAlias:
      return "_reshape_alias";
    case OpName::kResize_:
      return "resize_";
    case OpName::kResolveNegativeIndices:
      return "resolve_negative_indices";
    case OpName::kRmsNorm:
      return "rms_norm";
    case OpName::kRngSeed:
      return "seed";
    case OpName::kRngSetOffset:
      return "set_offset";
    case OpName::kRngSetSeed:
      return "set_current_seed";
    case OpName::kRngSetStateComponent:
      return "set_state_comp";
    case OpName::kRngStateUpdate:
      return "rng_state_update";
    case OpName::kRoll:
      return "roll";
    case OpName::kRound:
      return "round";
    case OpName::kRoundDecimalsOut:
      return "round.decimals_out";
    case OpName::kRoundOut:
      return "round.out";
    case OpName::kRshiftScalar:
      return "__rshift__.Scalar";
    case OpName::kRshiftTensor:
      return "__rshift__.Tensor";
    case OpName::kRsqrtOut:
      return "rsqrt.out";
    case OpName::kRsub:
      return "rsub";
    case OpName::kRsubTensor:
      return "rsub.Tensor";
    case OpName::kScalarTensor:
      return "scalar_tensor";
    case OpName::kScaledAddmm:
      return "_scaled_addmm";
    case OpName::kScaledAddmmOut:
      return "_scaled_addmm.out";
    case OpName::kScaledAddmm_:
      return "_scaled_addmm_";
    case OpName::kScaledDotProductFlashAttention:
      // We use the cudnn name as the pytorch logic calls the CPU version for
      // flash_attention rather than our implementation on non-CUDA devices, see
      // torch/aten/src/ATen/native/transformers/attention.cpp.
      // TODO(willfroom): Fix this upstream in pytorch.
      return "_scaled_dot_product_cudnn_attention";
    case OpName::kScaledDotProductFlashAttentionBackward:
      return "_scaled_dot_product_cudnn_attention_backward";
    case OpName::kScaledDotProductFusedAttentionOverrideable:
      return "_scaled_dot_product_fused_attention_overrideable";
    case OpName::kScaledDotProductFusedAttentionOverrideableBackward:
      return "_scaled_dot_product_fused_attention_overrideable_backward";
    case OpName::kScaledGroupedMm:
      return "_scaled_grouped_mm";
    case OpName::kScaledGroupedMmV2:
      return "_scaled_grouped_mm_v2";
    case OpName::kScaledGroupedMmV2Out:
      return "_scaled_grouped_mm_v2.out";
    case OpName::kScaledMm:
      return "_scaled_mm";
    case OpName::kScaledMmOut:
      return "_scaled_mm.out";
    case OpName::kScaledMmV2:
      return "_scaled_mm_v2";
    case OpName::kScaledMmV2Out:
      return "_scaled_mm_v2.out";
    case OpName::kScatterAddOut:
      return "scatter_add.out";
    case OpName::kScatterReduceOut:
      return "scatter.reduce_out";
    case OpName::kScatterReduceTwoOut:
      return "scatter_reduce.two_out";
    case OpName::kScatterSrcOut:
      return "scatter.src_out";
    case OpName::kScatterValueOut:
      return "scatter.value_out";
    case OpName::kScatterValueReduceOut:
      return "scatter.value_reduce_out";
    case OpName::kSearchsortedScalar:
      return "searchsorted.Scalar";
    case OpName::kSearchsortedScalarOut:
      return "searchsorted.Scalar_out";
    case OpName::kSearchsortedTensor:
      return "searchsorted.Tensor";
    case OpName::kSearchsortedTensorOut:
      return "searchsorted.Tensor_out";
    case OpName::kSegmentReduce:
      return "segment_reduce";
    case OpName::kSelectBackward:
      return "select_backward";
    case OpName::kSelectScatter:
      return "select_scatter";
    case OpName::kSelectScatterOut:
      return "select_scatter.out";
    case OpName::kSetDimensionLogicalSize:
      return "_set_dimension_logical_size";
    case OpName::kSet_:
      return "set_";
    case OpName::kSet_SourceStorage:
      return "set_.source_Storage";
    case OpName::kSet_SourceStorageOffset:
      return "set_.source_Storage_storage_offset";
    case OpName::kSet_SourceTensor:
      return "set_.source_Tensor";
    case OpName::kSgnOut:
      return "sgn.out";
    case OpName::kSigmoidBackwardGradInput:
      return "sigmoid_backward.grad_input";
    case OpName::kSigmoidOut:
      return "sigmoid.out";
    case OpName::kSignOut:
      return "sign.out";
    case OpName::kSignbitOut:
      return "signbit.out";
    case OpName::kSiluBackward:
      return "silu_backward";
    case OpName::kSiluBackwardGradInput:
      return "silu_backward.grad_input";
    case OpName::kSiluOut:
      return "silu.out";
    case OpName::kSinOut:
      return "sin.out";
    case OpName::kSinhOut:
      return "sinh.out";
    case OpName::kSlice:
      return "slice";
    case OpName::kSliceBackward:
      return "slice_backward";
    case OpName::kSliceScatter:
      return "slice_scatter";
    case OpName::kSliceScatterOut:
      return "slice_scatter.out";
    case OpName::kSoftmaxBackwardDataOut:
      return "_softmax_backward_data.out";
    case OpName::kSoftmaxOut:
      return "_softmax.out";
    case OpName::kSoftplusBackwardGradInput:
      return "softplus_backward.grad_input";
    case OpName::kSoftplusOut:
      return "softplus.out";
    case OpName::kSoftshrinkBackwardGradInput:
      return "softshrink_backward.grad_input";
    case OpName::kSoftshrinkOut:
      return "softshrink.out";
    case OpName::kSortValuesStable:
      return "sort.values_stable";
    case OpName::kSparseCooTensorWithDims:
      return "_sparse_coo_tensor_with_dims";
    case OpName::kSparseCooTensorWithDimsAndTensors:
      return "_sparse_coo_tensor_with_dims_and_tensors";
    case OpName::kSparseDenseMatmul:
      return "_sparse_dense_matmul";
    case OpName::kSparseDenseMatmulActivationUnstack:
      return "_sparse_dense_matmul_activation_unstack";
    case OpName::kSparseDenseMatmulGradWithAdagrad:
      return "_sparse_dense_matmul_grad_with_adagrad";
    case OpName::kSparseDenseMatmulGradWithAdam:
      return "_sparse_dense_matmul_grad_with_adam";
    case OpName::kSparseDenseMatmulGradWithSgd:
      return "_sparse_dense_matmul_grad_with_sgd";
    case OpName::kSparseDenseMatmulGradientStack:
      return "_sparse_dense_matmul_gradient_stack";
    case OpName::kSparseDim:
      return "sparse_dim";
    case OpName::kSparseGather:
      return "_sparse_gather";
    case OpName::kSparseGatherBackward:
      return "_sparse_gather_backward";
    case OpName::kSparseIota:
      return "_sparse_iota";
    case OpName::kSparseMapRow:
      return "_sparse_map_row";
    case OpName::kSparseResizeAndClear_:
      return "sparse_resize_and_clear_";
    case OpName::kSparseResize_:
      return "sparse_resize_";
    case OpName::kSplitWithSizesCopyOut:
      return "split_with_sizes_copy.out";
    case OpName::kSqrtOut:
      return "sqrt.out";
    case OpName::kStack:
      return "stack";
    case OpName::kStackOut:
      return "stack.out";
    case OpName::kStdCorrection:
      return "std.correction";
    case OpName::kStdCorrectionOut:
      return "std.correction_out";
    case OpName::kSub:
      return "sub";
    case OpName::kSubOut:
      return "sub.out";
    case OpName::kSubTensor:
      return "sub.Tensor";
    case OpName::kSub_Tensor:
      return "sub_.Tensor";
    case OpName::kSum:
      return "sum";
    case OpName::kSumIntListOut:
      return "sum.IntList_out";
    case OpName::kTake:
      return "take";
    case OpName::kTakeOut:
      return "take.out";
    case OpName::kTanOut:
      return "tan.out";
    case OpName::kTanhBackwardGradInput:
      return "tanh_backward.grad_input";
    case OpName::kTanhOut:
      return "tanh.out";
    case OpName::kThnnFusedGruCell:
      return "_thnn_fused_gru_cell";
    case OpName::kThnnFusedGruCellBackward:
      return "_thnn_fused_gru_cell_backward";
    case OpName::kThnnFusedGruCellOut:
      return "_thnn_fused_gru_cell.out";
    case OpName::kThnnFusedLstmCell:
      return "_thnn_fused_lstm_cell";
    case OpName::kThnnFusedLstmCellBackwardImpl:
      return "_thnn_fused_lstm_cell_backward_impl";
    case OpName::kThnnFusedLstmCellOut:
      return "_thnn_fused_lstm_cell.out";
    case OpName::kThresholdBackwardGradInput:
      return "threshold_backward.grad_input";
    case OpName::kThresholdOut:
      return "threshold.out";
    case OpName::kTo:
      return "to";
    case OpName::kToCopy:
      return "_to_copy";
    case OpName::kToDense:
      return "_to_dense";
    case OpName::kTopkValues:
      return "topk.values";
    case OpName::kTorchTpuInternalConstant:
      return "_torchtpu_internal_constant";
    case OpName::kTorchTpuInternalDataDependency:
      return "_torchtpu_internal_data_dependency";
    case OpName::kTorchTpuInternalInvokeSubgraph:
      return "_torchtpu_internal_invoke_subgraph";
    case OpName::kTorchTpuInternalWhileLoop:
      return "_torchtpu_internal_while_loop";
    case OpName::kTorchTpuInternalZeroSize:
      return "_torchtpu_internal_zero_size";
    case OpName::kTorchTpuOptimizationBarrier:
      return "_optimization_barrier";
    case OpName::kTorchTpuStorageAllocate:
      return "storage.allocate";
    case OpName::kTpuGruInput:
      return "_gru_input";
    case OpName::kTpuGruInputBackward:
      return "_gru_input_backward";
    case OpName::kTpuGruInputForwardCached:
      return "_gru_input_forward_cached";
    case OpName::kTpuLinearCrossEntropyBatchChunkedNoReductionBackward:
      return "_linear_cross_entropy_batch_chunked_no_reduction_backward";
    case OpName::kTpuLstmInput:
      return "_lstm_input";
    case OpName::kTpuLstmInputBackward:
      return "_lstm_input_backward";
    case OpName::kTpuLstmInputForwardCached:
      return "_lstm_input_forward_cached";
    case OpName::kTransformerEncoderLayerFwd:
      return "_transformer_encoder_layer_fwd";
    case OpName::kTrilIndices:
      return "tril_indices";
    case OpName::kTrilOut:
      return "tril.out";
    case OpName::kTriuOut:
      return "triu.out";
    case OpName::kTruncOut:
      return "trunc.out";
    case OpName::kUnfold:
      return "unfold";
    case OpName::kUnfoldBackward:
      return "unfold_backward";
    case OpName::kUniform_:
      return "uniform_";
    case OpName::kUnique2:
      return "_unique2";
    case OpName::kUniqueConsecutive:
      return "unique_consecutive";
    case OpName::kUniqueCountsFromSorted:
      return "unique_counts_from_sorted";
    case OpName::kUniqueDim:
      return "unique_dim";
    case OpName::kUniqueDimConsecutive:
      return "unique_dim_consecutive";
    case OpName::kUniqueSortAndCount:
      return "unique_sort_and_count";
    case OpName::kUniqueValuesFromSorted:
      return "unique_values_from_sorted";
    case OpName::kUnsqueeze:
      return "unsqueeze";
    case OpName::kUnsqueezeCopy:
      return "unsqueeze_copy";
    case OpName::kUnsqueezeCopyOut:
      return "unsqueeze_copy.out";
    case OpName::kUnsqueeze_:
      return "unsqueeze_";
    case OpName::kUntypedStorageResize_:
      return "untyped_storage_resize_";
    case OpName::kUpsampleBicubic2dAaOut:
      return "_upsample_bicubic2d_aa.out";
    case OpName::kUpsampleBicubic2dBackwardGradInput:
      return "upsample_bicubic2d_backward.grad_input";
    case OpName::kUpsampleBicubic2dOut:
      return "upsample_bicubic2d.out";
    case OpName::kUpsampleBilinear2dAaOut:
      return "_upsample_bilinear2d_aa.out";
    case OpName::kUpsampleBilinear2dBackwardGradInput:
      return "upsample_bilinear2d_backward.grad_input";
    case OpName::kUpsampleBilinear2dOut:
      return "upsample_bilinear2d.out";
    case OpName::kUpsampleLinear1dBackwardGradInput:
      return "upsample_linear1d_backward.grad_input";
    case OpName::kUpsampleLinear1dOut:
      return "upsample_linear1d.out";
    case OpName::kUpsampleNearest1dBackwardGradInput:
      return "upsample_nearest1d_backward.grad_input";
    case OpName::kUpsampleNearest1dOut:
      return "upsample_nearest1d.out";
    case OpName::kUpsampleNearest2dBackwardGradInput:
      return "upsample_nearest2d_backward.grad_input";
    case OpName::kUpsampleNearest2dOut:
      return "upsample_nearest2d.out";
    case OpName::kUpsampleNearest3dBackwardGradInput:
      return "upsample_nearest3d_backward.grad_input";
    case OpName::kUpsampleNearest3dOut:
      return "upsample_nearest3d.out";
    case OpName::kUpsampleNearestExact1dBackwardGradInput:
      return "_upsample_nearest_exact1d_backward.grad_input";
    case OpName::kUpsampleNearestExact1dOut:
      return "_upsample_nearest_exact1d.out";
    case OpName::kUpsampleNearestExact2dBackwardGradInput:
      return "_upsample_nearest_exact2d_backward.grad_input";
    case OpName::kUpsampleNearestExact2dOut:
      return "_upsample_nearest_exact2d.out";
    case OpName::kUpsampleNearestExact3dBackwardGradInput:
      return "_upsample_nearest_exact3d_backward.grad_input";
    case OpName::kUpsampleNearestExact3dOut:
      return "_upsample_nearest_exact3d.out";
    case OpName::kValues:
      return "values";
    case OpName::kValuesInternal:
      return "_values";
    case OpName::kVar:
      return "var";
    case OpName::kVarCorrection:
      return "var.correction";
    case OpName::kVarCorrectionOut:
      return "var.correction_out";
    case OpName::kVarMeanCorrection:
      return "var_mean.correction";
    case OpName::kVarOut:
      return "var.out";
    case OpName::kVdot:
      return "vdot";
    case OpName::kView:
      return "view";
    case OpName::kViewAsComplex:
      return "view_as_complex";
    case OpName::kViewAsReal:
      return "view_as_real";
    case OpName::kWeightNormInterface:
      return "_weight_norm_interface";
    case OpName::kWeightNormInterfaceBackward:
      return "_weight_norm_interface_backward";
    case OpName::kWhereSelf:
      return "where.self";
    case OpName::kWhereSelfOut:
      return "where.self_out";
    case OpName::kXlogyOutTensor:
      return "xlogy.OutTensor";
    case OpName::kZero_:
      return "zero_";
    case OpName::kZeros:
      return "zeros";
    case OpName::kZerosLike:
      return "zeros_like";
      // go/keep-sorted end
      // Deliberately omitting default case to let the C++ compiler enforce that
      // all cases are handled.
  }
}  // NOLINT(readability/fn_size)

template <typename Sink>
void AbslStringify(Sink& sink, OpName op_name) {
  sink.Append(ToString(op_name));
}
inline std::ostream& operator<<(std::ostream& os, const OpName op_name) {
  return os << ToString(op_name);
}

// Returns the base name of the op, i.e. as it would appear in user PyTorch
// code. For example, both kAdd and kAddOut -> "add" as a user doesn't write
// "add.out(...)" in their code. This should be used for error reporting.
[[nodiscard]] std::string_view ToBaseName(OpName op_name);

// Side-effect and collective classification of an operation or MLIR module:
//   - kNone: pure computation with no observable effects beyond returned
//   buffers.
//   - kLocal: local side effects (e.g., I/O, unparsed/effectful custom calls)
//     that must be retained against dead-code elimination without cross-rank
//     collective ordering.
//   - kCollective: collective or cross-rank communication (also implies local
//     side effects) that must stay globally ordered across ranks and streams.
enum class OpSideEffects : uint8_t {
  kNone = 0,
  kLocal = 1,
  kCollective = 2,
};

[[nodiscard]] constexpr OpSideEffects MergeOpSideEffects(
    const OpSideEffects a, const OpSideEffects b) {
  return std::max(a, b);
}

[[nodiscard]] constexpr bool HasSideEffects(const OpSideEffects side_effects) {
  return side_effects != OpSideEffects::kNone;
}

[[nodiscard]] constexpr bool HasCollectives(const OpSideEffects side_effects) {
  return side_effects == OpSideEffects::kCollective;
}

inline std::ostream& operator<<(std::ostream& os,
                                const OpSideEffects side_effects) {
  switch (side_effects) {
    case OpSideEffects::kNone:
      return os << "kNone";
    case OpSideEffects::kLocal:
      return os << "kLocal";
    case OpSideEffects::kCollective:
      return os << "kCollective";
  }
}

// Returns true if the op is a distributed op.
[[nodiscard]] inline bool IsDistributedOp(OpName op_name) {
  switch (op_name) {
    case OpName::kDistributedAllGather:
    case OpName::kDistributedAllGatherDim:
    case OpName::kDistributedAllGatherIntoTensor:
    case OpName::kDistributedAllReduce:
    case OpName::kDistributedAllToAll:
    case OpName::kDistributedAllToAllSingle:
    case OpName::kDistributedBarrier:
    case OpName::kDistributedBroadcast:
    case OpName::kDistributedRecv:
    case OpName::kDistributedSend:
    case OpName::kDistributedGather:
    case OpName::kDistributedReduceScatter:
    case OpName::kDistributedReduceScatterDim:
    case OpName::kDistributedReduceScatterTensor:
    case OpName::kDistributedReduceScatterTensorCoalesced:
    case OpName::kDistributedScatter:
    case OpName::kRaggedAllToAll:
    case OpName::kRaggedAllToAllOut:
      return true;
    default:
      return false;
  }
}

// Returns true if the op is a constant op, i.e. one that creates a tensor
// with a known value in all positions. This includes the "empty" ops,
// which fill the buffer with a deterministic value.
[[nodiscard]] inline bool IsConstantOp(OpName op_name) {
  switch (op_name) {
    case OpName::kEmpty:
    case OpName::kEmptyMemoryFormat:
    case OpName::kEmptyStrided:
    case OpName::kTorchTpuInternalConstant:
    case OpName::kTorchTpuInternalZeroSize:
      return true;
    default:
      return false;
  }
}

// Returns true if the op would would be metadata-only on CUDA.
// When creating these ops, we should usually not need to materialize them,
// even in kDeferNever mode.
[[nodiscard]] inline bool IsMetadataOnly(OpName op_name) {
  switch (op_name) {
    case OpName::kAlias:
    case OpName::kAsStrided:
    case OpName::kAsStridedInverse:
    case OpName::kReshapeAlias:
    case OpName::kUnsqueeze:
    case OpName::kUnsqueezeCopy:
    case OpName::kUnsqueezeCopyOut:
    case OpName::kUnsqueeze_:
    case OpName::kView:
    case OpName::kViewAsComplex:
    case OpName::kViewAsReal:
      // On CUDA, view operations are not separate kernels, they're just read
      // patterns from a provided CUDA buffer.
      // Similarly, writes to buffers are just pointer dereferences.
      return true;
    case OpName::kDetach:
    case OpName::kDetach_:
      // Detach removes the grad tensor on the CPU, but doesn't have any
      // associated compute.
      return true;
    case OpName::kEmpty:
    case OpName::kEmptyMemoryFormat:
    case OpName::kEmptyStrided:
      // "Empty" ops on CUDA are allocation events, which don't have any
      // associated compute.
      return true;
    case OpName::kTorchTpuInternalConstant:
      // Constant ops are compiled-mode only.
      return true;
    case OpName::kTorchTpuInternalZeroSize:
      // Zero-size ops don't need to be early-materialized as they have nothing
      // to compute.
      return true;
    case OpName::kResize_:
      // Resize_ behaves either like a view or allocation event, depending on
      // if it is increasing or decreasing the tensor size.
      // Either way, there's no associated compute.
      return true;
    case OpName::kSet_:
    case OpName::kSet_SourceStorage:
    case OpName::kSet_SourceStorageOffset:
    case OpName::kSet_SourceTensor:
      // The "set" ops change the relationship between a Tensor and storage, but
      // don't change the values in that storage.
      return true;
    default:
      return false;
  }
}
namespace internal {

// Specialization for `OpName`.
template <>
struct Fingerprint64Impl<OpName, /*kIsSmallIntegral=*/false> {
  [[nodiscard]] static FingerprintType Compute(const OpName op_name) {
    // The string op names are unique and stable as they are used for
    // registering ops with PyTorch.
    return Fingerprint(ToString(op_name));
  }
};

}  // namespace internal

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_OPS_OP_NAMES_H_
