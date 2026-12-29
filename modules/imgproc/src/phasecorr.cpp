// This file is a part of OpenCV project.
// See opencv/LICENSE and http://opencv.org/license.html for the actual licensing terms.
// See also opencv/doc/LICENSE_CHANGE_NOTICE.txt. Below is the original license:

/*********************************************************************
 * Software License Agreement (BSD License)
 *
 *  Copyright (c) 2008-2011, William Lucas
 *  All rights reserved.
 *
 *  Redistribution and use in source and binary forms, with or without
 *  modification, are permitted provided that the following conditions
 *  are met:
 *
 *   * Redistributions of source code must retain the above copyright
 *     notice, this list of conditions and the following disclaimer.
 *   * Redistributions in binary form must reproduce the above
 *     copyright notice, this list of conditions and the following
 *     disclaimer in the documentation and/or other materials provided
 *     with the distribution.
 *   * Neither the name of the Willow Garage nor the names of its
 *     contributors may be used to endorse or promote products derived
 *     from this software without specific prior written permission.
 *
 *  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
 *  "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
 *  LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
 *  FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
 *  COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
 *  INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
 *  BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
 *  LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 *  CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
 *  LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
 *  ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 *  POSSIBILITY OF SUCH DAMAGE.
 *********************************************************************/

#include "precomp.hpp"
#include "phasecorr_internal.hpp"
#include <limits>
#include <vector>
#include "opencv2/core/hal/intrin.hpp"

namespace cv
{

template<typename T>
static T normalizedCrossPowerReal(T a, T b)
{
    const T product = a * b;
    return product / (std::abs(product) + std::numeric_limits<T>::epsilon());
}

template<typename T>
static void normalizedCrossPowerPair(T& ar, T& ai, T br, T bi)
{
    // Match the intermediate precision of mulSpectrums, magSpectrums and divSpectrums.
    const double conjugateIm = -(double)bi;
    const double re = (T)((double)ar * br - (double)ai * conjugateIm);
    const double im = (T)((double)ar * conjugateIm + (double)ai * br);
    const double mag = (T)std::sqrt(re * re + im * im);
    const double magSquared = mag * mag;
    const double denom = magSquared + std::numeric_limits<T>::epsilon();
    ar = (T)((re * mag + im * 0.0) / denom);
    ai = (T)((im * mag - re * 0.0) / denom);
}

#if CV_SIMD_64F || CV_SIMD_SCALABLE_64F
static inline void crossPowerProduct(const v_float64& ar, const v_float64& ai,
                                     const v_float64& br, const v_float64& bi,
                                     v_float64& re, v_float64& im)
{
    const v_float64 conjugateIm = v_xor(bi, vx_setall_f64(-0.0));
    re = v_fma(ar, br, v_mul(ai, bi));
    im = v_fma(ar, conjugateIm, v_mul(ai, br));
}

static inline void normalizeCrossPower(v_float64& re, v_float64& im,
                                       const v_float64& mag, const v_float64& eps)
{
    // The magnitude's imaginary component is zero in the packed spectrum.
    const v_float64 zero = vx_setzero_f64();
    const v_float64 denom = v_add(v_mul(mag, mag), eps);
    const v_float64 numerRe = v_fma(re, mag, v_mul(im, zero));
    const v_float64 numerIm = v_fma(im, mag, v_mul(re, vx_setall_f64(-0.0)));
    re = v_div(numerRe, denom);
    im = v_div(numerIm, denom);
}
#endif

static int normalizedCrossPowerRow(float* a, const float* b, int end)
{
    int j = 1;
#if CV_SIMD_64F || CV_SIMD_SCALABLE_64F
    const int step = 2 * VTraits<v_float32>::vlanes();
    const v_float64 eps = vx_setall_f64(FLT_EPSILON);
    for (; j <= end - step; j += step)
    {
        v_float32 ar, ai, br, bi;
        v_load_deinterleave(a + j, ar, ai);
        v_load_deinterleave(b + j, br, bi);
        v_float64 re0, im0, re1, im1;
        crossPowerProduct(v_cvt_f64(ar), v_cvt_f64(ai), v_cvt_f64(br), v_cvt_f64(bi), re0, im0);
        crossPowerProduct(v_cvt_f64_high(ar), v_cvt_f64_high(ai),
                          v_cvt_f64_high(br), v_cvt_f64_high(bi), re1, im1);
        const v_float32 re = v_cvt_f32(re0, re1);
        const v_float32 im = v_cvt_f32(im0, im1);
        re0 = v_cvt_f64(re);
        re1 = v_cvt_f64_high(re);
        im0 = v_cvt_f64(im);
        im1 = v_cvt_f64_high(im);
        const v_float32 mag = v_cvt_f32(v_magnitude(re0, im0), v_magnitude(re1, im1));
        normalizeCrossPower(re0, im0, v_cvt_f64(mag), eps);
        normalizeCrossPower(re1, im1, v_cvt_f64_high(mag), eps);
        v_store_interleave(a + j, v_cvt_f32(re0, re1), v_cvt_f32(im0, im1));
    }
#else
    CV_UNUSED(a); CV_UNUSED(b); CV_UNUSED(end);
#endif
    return j;
}

static int normalizedCrossPowerRow(double* a, const double* b, int end)
{
    int j = 1;
#if CV_SIMD_64F || CV_SIMD_SCALABLE_64F
    const int step = 2 * VTraits<v_float64>::vlanes();
    const v_float64 eps = vx_setall_f64(DBL_EPSILON);
    for (; j <= end - step; j += step)
    {
        v_float64 ar, ai, br, bi, re, im;
        v_load_deinterleave(a + j, ar, ai);
        v_load_deinterleave(b + j, br, bi);
        crossPowerProduct(ar, ai, br, bi, re, im);
        normalizeCrossPower(re, im, v_magnitude(re, im), eps);
        v_store_interleave(a + j, re, im);
    }
#else
    CV_UNUSED(a); CV_UNUSED(b); CV_UNUSED(end);
#endif
    return j;
}

template<typename T>
static void normalizedCrossPowerSpectrum(Mat& a, const Mat& b)
{
    // Single-channel packed spectra can be flattened only for contiguous column vectors.
    const bool is1d = a.rows == 1 || (a.cols == 1 && a.isContinuous() && b.isContinuous());
    const int rows = is1d ? 1 : a.rows;
    const int cols = is1d ? a.cols + a.rows - 1 : a.cols;
    const bool evenCols = cols % 2 == 0;
    const int end = cols - evenCols;
    for (int y = 0; y < rows; ++y)
    {
        T* ar = a.ptr<T>(y);
        const T* br = b.ptr<T>(y);
        for (int j = normalizedCrossPowerRow(ar, br, end); j < end; j += 2)
            normalizedCrossPowerPair(ar[j], ar[j + 1], br[j], br[j + 1]);
    }

    // The first and (for even widths) last columns contain vertically packed pairs.
    // In a one-dimensional transform, these boundary slots are both real.
    for (int x = 0; x < (evenCols ? 2 : 1); ++x)
    {
        const int offset = x == 0 ? 0 : end;
        T* ar = a.ptr<T>() + offset;
        const T* br = b.ptr<T>() + offset;
        const size_t stepA = a.step1(), stepB = b.step1();
        ar[0] = normalizedCrossPowerReal(ar[0], br[0]);
        for (int y = 1; y < rows - 1; y += 2)
            normalizedCrossPowerPair(ar[y * stepA], ar[(y + 1) * stepA],
                                     br[y * stepB], br[(y + 1) * stepB]);
        if (rows % 2 == 0)
            ar[(rows - 1) * stepA] = normalizedCrossPowerReal(ar[(rows - 1) * stepA], br[(rows - 1) * stepB]);
    }
}

void fftShift(InputOutputArray _out)
{
    Mat out = _out.getMat();

    if(out.rows == 1 && out.cols == 1)
    {
        // trivially shifted.
        return;
    }

    std::vector<Mat> planes;
    split(out, planes);

    int xMid = out.cols >> 1;
    int yMid = out.rows >> 1;

    bool is_1d = xMid == 0 || yMid == 0;

    if(is_1d)
    {
        const bool isRow = out.rows == 1;
        const int is_odd = isRow ? (out.cols % 2 == 1) : (out.rows % 2 == 1);
        const int halfLen = isRow ? xMid : yMid;

        for(size_t i = 0; i < planes.size(); i++)
        {
            Mat tmp;
            const Rect r0 = isRow ? Rect(0, 0, halfLen + is_odd, 1) : Rect(0, 0, 1, halfLen + is_odd);
            const Rect r1 = isRow ? Rect(halfLen + is_odd, 0, halfLen, 1) : Rect(0, halfLen + is_odd, 1, halfLen);
            const Rect d0 = isRow ? Rect(0, 0, halfLen, 1) : Rect(0, 0, 1, halfLen);
            const Rect d1 = isRow ? Rect(halfLen, 0, halfLen + is_odd, 1) : Rect(0, halfLen, 1, halfLen + is_odd);

            planes[i](r0).copyTo(tmp);
            planes[i](r1).copyTo(planes[i](d0));
            tmp.copyTo(planes[i](d1));
        }
    }
    else
    {
        int isXodd = out.cols % 2 == 1;
        int isYodd = out.rows % 2 == 1;
        for(size_t i = 0; i < planes.size(); i++)
        {
            // perform quadrant swaps...
            Mat q0(planes[i], Rect(0,    0,    xMid + isXodd, yMid + isYodd));
            Mat q1(planes[i], Rect(xMid + isXodd, 0,    xMid, yMid + isYodd));
            Mat q2(planes[i], Rect(0,    yMid + isYodd, xMid + isXodd, yMid));
            Mat q3(planes[i], Rect(xMid + isXodd, yMid + isYodd, xMid, yMid));

            if(!(isXodd || isYodd))
            {
                Mat tmp;
                q0.copyTo(tmp);
                q3.copyTo(q0);
                tmp.copyTo(q3);

                q1.copyTo(tmp);
                q2.copyTo(q1);
                tmp.copyTo(q2);
            }
            else
            {
                Mat tmp0, tmp1, tmp2 ,tmp3;
                q0.copyTo(tmp0);
                q1.copyTo(tmp1);
                q2.copyTo(tmp2);
                q3.copyTo(tmp3);

                tmp0.copyTo(planes[i](Rect(xMid, yMid, xMid + isXodd, yMid + isYodd)));
                tmp3.copyTo(planes[i](Rect(0, 0, xMid, yMid)));

                tmp1.copyTo(planes[i](Rect(0, yMid, xMid, yMid + isYodd)));
                tmp2.copyTo(planes[i](Rect(xMid, 0, xMid + isXodd, yMid)));
            }
        }
    }

    merge(planes, out);
}

static Point2d weightedCentroid(InputArray _src, cv::Point peakLocation, cv::Size weightBoxSize, double* response)
{
    Mat src = _src.getMat();

    int type = src.type();
    CV_Assert( type == CV_32FC1 || type == CV_64FC1 );

    int minr = peakLocation.y - (weightBoxSize.height >> 1);
    int maxr = peakLocation.y + (weightBoxSize.height >> 1);
    int minc = peakLocation.x - (weightBoxSize.width  >> 1);
    int maxc = peakLocation.x + (weightBoxSize.width  >> 1);

    Point2d centroid;
    double sumIntensity = 0.0;

    // clamp the values to min and max if needed.
    if(minr < 0)
    {
        minr = 0;
    }

    if(minc < 0)
    {
        minc = 0;
    }

    if(maxr > src.rows - 1)
    {
        maxr = src.rows - 1;
    }

    if(maxc > src.cols - 1)
    {
        maxc = src.cols - 1;
    }

    if(type == CV_32FC1)
    {
        const float* dataIn = src.ptr<float>();
        dataIn += minr*src.cols;
        for(int y = minr; y <= maxr; y++)
        {
            for(int x = minc; x <= maxc; x++)
            {
                centroid.x   += (double)x*dataIn[x];
                centroid.y   += (double)y*dataIn[x];
                sumIntensity += (double)dataIn[x];
            }

            dataIn += src.cols;
        }
    }
    else
    {
        const double* dataIn = src.ptr<double>();
        dataIn += minr*src.cols;
        for(int y = minr; y <= maxr; y++)
        {
            for(int x = minc; x <= maxc; x++)
            {
                centroid.x   += (double)x*dataIn[x];
                centroid.y   += (double)y*dataIn[x];
                sumIntensity += dataIn[x];
            }

            dataIn += src.cols;
        }
    }

    if(response)
        *response = sumIntensity;

    sumIntensity += DBL_EPSILON; // prevent div0 problems...

    centroid.x /= sumIntensity;
    centroid.y /= sumIntensity;

    return centroid;
}

}

cv::Point2d cv::phaseCorrelate(InputArray _src1, InputArray _src2, InputArray _window, double* response)
{
    CV_INSTRUMENT_REGION();

    Mat src1 = _src1.getMat();
    Mat src2 = _src2.getMat();
    Mat window = _window.getMat();

    CV_Assert( src1.type() == src2.type());
    CV_Assert( src1.type() == CV_32FC1 || src1.type() == CV_64FC1 );
    CV_Assert( src1.size == src2.size);

    if(!window.empty())
    {
        CV_Assert( src1.type() == window.type());
        CV_Assert( src1.size == window.size);
    }

    int M = getOptimalDFTSize(src1.rows);
    int N = getOptimalDFTSize(src1.cols);

    Mat padded1, padded2, paddedWin;

    if(M != src1.rows || N != src1.cols)
    {
        copyMakeBorder(src1, padded1, 0, M - src1.rows, 0, N - src1.cols, BORDER_CONSTANT, Scalar::all(0));
        copyMakeBorder(src2, padded2, 0, M - src2.rows, 0, N - src2.cols, BORDER_CONSTANT, Scalar::all(0));

        if(!window.empty())
        {
            copyMakeBorder(window, paddedWin, 0, M - window.rows, 0, N - window.cols, BORDER_CONSTANT, Scalar::all(0));
        }
    }
    else if(window.empty())
    {
        padded1 = src1;
        padded2 = src2;
    }
    else
    {
        multiply(window, src1, padded1);
        multiply(window, src2, padded2);
    }

    Mat C, FFT2;

    // perform window multiplication if available
    if(!paddedWin.empty())
    {
        // apply window to both images before proceeding...
        multiply(paddedWin, padded1, padded1);
        multiply(paddedWin, padded2, padded2);
    }

    // execute phase correlation equation
    // Reference: https://en.wikipedia.org/wiki/Phase_correlation
    dft(padded1, C, DFT_REAL_OUTPUT);
    dft(padded2, FFT2, DFT_REAL_OUTPUT);

    if (C.depth() == CV_32F)
        normalizedCrossPowerSpectrum<float>(C, FFT2);
    else
        normalizedCrossPowerSpectrum<double>(C, FFT2);
    FFT2.release();

    idft(C, C); // gives us the nice peak shift location...

    fftShift(C); // shift the energy to the center of the frame.

    // locate the highest peak
    Point peakLoc;
    minMaxLoc(C, NULL, NULL, NULL, &peakLoc);

    // get the phase shift with sub-pixel accuracy, 5x5 window seems about right here...
    Point2d t;
    t = weightedCentroid(C, peakLoc, Size(5, 5), response);

    // max response is M*N (not exactly, might be slightly larger due to rounding errors)
    if(response)
        *response /= M*N;

    // adjust shift relative to image center...
    Point2d center(padded1.cols / 2, padded1.rows / 2);

    return (center - t);
}


void cv::createHanningWindow(OutputArray _dst, cv::Size winSize, int type)
{
    CV_INSTRUMENT_REGION();

    CV_Assert( type == CV_32FC1 || type == CV_64FC1 );
    CV_Assert( winSize.width > 1 && winSize.height > 1 );

    _dst.create(winSize, type);
    Mat dst = _dst.getMat();

    int rows = dst.rows, cols = dst.cols;

    AutoBuffer<double> _wc(cols);
    double* const wc = _wc.data();

    double coeff0 = 2.0 * CV_PI / (double)(cols - 1), coeff1 = 2.0 * CV_PI / (double)(rows - 1);
    int c = 0;
#if CV_SIMD_64F || CV_SIMD_SCALABLE_64F
    const int nlanes32 = VTraits<v_float32>::vlanes();
    const int nlanes64 = VTraits<v_float64>::vlanes();
    const int max_nlanes = VTraits<v_float64>::max_nlanes;
    std::array<double, max_nlanes> index;
    std::iota(index.data(), index.data()+max_nlanes, 0.f);
    v_float64 vindex = vx_load(index.data());
    v_float64 delta = vx_setall_f64(VTraits<v_float64>::vlanes());
    v_float64 vcoeff0 = vx_setall_f64(coeff0);
    v_float64 one = vx_setall_f64(1.f);
    v_float64 half = vx_setall_f64(0.5f);
    for (; c <= cols - nlanes64; c += nlanes64)
    {
        v_float64 v = v_mul(half, v_sub(one, v_cos(v_mul(vcoeff0, vindex))));
        vx_store(wc + c, v);
        vindex = v_add(vindex, delta);
    }
#endif
    for(; c < cols; c++)
        wc[c] = 0.5 * (1.0 - cos(coeff0 * c));

    if(dst.depth() == CV_32F)
    {
        for(int i = 0; i < rows; i++)
        {
            float* dstData = dst.ptr<float>(i);
            double wr = 0.5 * (1.0 - cos(coeff1 * i));
            int j = 0;
#if CV_SIMD_64F || CV_SIMD_SCALABLE_64F
            v_float64 vwr = vx_setall_f64(wr);
            for (; j <= cols - nlanes32; j += nlanes32)
            {
                v_float64 v0 = v_mul(vwr, vx_load(wc + j));
                v_float64 v1 = v_mul(vwr, vx_load(wc + j + nlanes64));
                vx_store(dstData + j, v_cvt_f32(v0, v1));
            }
#endif
            for(; j < cols; j++)
                dstData[j] = (float)(wr * wc[j]);
        }
    }
    else
    {
        for(int i = 0; i < rows; i++)
        {
            double* dstData = dst.ptr<double>(i);
            double wr = 0.5 * (1.0 - cos(coeff1 * i));
            int j = 0;
#if CV_SIMD_64F || CV_SIMD_SCALABLE_64F
            v_float64 vwr = vx_setall_f64(wr);
            for (; j <= cols - nlanes64; j += nlanes64)
            {
                v_float64 v = v_mul(vwr, vx_load(wc + j));
                vx_store(dstData + j, v);
            }
#endif
            for(; j < cols; j++)
                dstData[j] = wr * wc[j];
        }
    }

    // perform batch sqrt for SSE performance gains
    cv::sqrt(dst, dst);
}
