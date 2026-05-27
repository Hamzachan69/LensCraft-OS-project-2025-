#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <thread>
#include <semaphore.h>
#include <cstring>
#include <string>

// POSIX semaphore for thread synchronization
static sem_t semStartBlur;

// Worker thread: waits, then replaces background pixels with blurred ones
void blurRegion(const cv::Mat& src,
                const cv::Mat& blurred,
                const cv::Mat& fgMask,
                cv::Mat& dst,
                int startRow,
                int endRow)
{
    // Wait until main thread posts
    sem_wait(&semStartBlur);

    for (int r = startRow; r < endRow; ++r) {
        const cv::Vec3b* srcRow  = src.ptr<cv::Vec3b>(r);
        const cv::Vec3b* blurRow = blurred.ptr<cv::Vec3b>(r);
        const uchar*     maskRow = fgMask.ptr<uchar>(r);
        cv::Vec3b*       dstRow  = dst.ptr<cv::Vec3b>(r);

        for (int c = 0; c < src.cols; ++c) {
            // background if mask==0
            dstRow[c] = (maskRow[c] == 0) ? blurRow[c] : srcRow[c];
        }
    }
}

int main(int argc, char** argv)
{
    bool useGray = false;
    std::string inputPath, outputPath;

    // ----------------
    // Argument parsing
    // ----------------
    if (argc == 4 && std::strcmp(argv[1], "-g") == 0) {
        useGray    = true;
        inputPath  = argv[2];
        outputPath = argv[3];
    }
    else if (argc == 3) {
        inputPath  = argv[1];
        outputPath = argv[2];
    }
    else {
        std::cerr << "Usage: " << argv[0] << " [-g] <input.png> <output.png>\n";
        return 1;
    }

    // ----------------
    // Load source image
    // ----------------
    cv::Mat src = cv::imread(inputPath, cv::IMREAD_COLOR);
    if (src.empty()) {
        std::cerr << "Error: Cannot open image at " << inputPath << "\n";
        return 1;
    }

    // ----------------------
    // Segmentation: GrabCut
    // ----------------------
    cv::Mat mask(src.size(), CV_8UC1, cv::Scalar(cv::GC_PR_BGD));
    cv::Rect rect(10, 10, src.cols - 20, src.rows - 20);
    cv::Mat bgModel, fgModel;
    cv::grabCut(src, mask, rect, bgModel, fgModel, 5, cv::GC_INIT_WITH_RECT);

    // Create binary foreground mask
    cv::Mat fgMask(src.size(), CV_8UC1);
    for (int r = 0; r < mask.rows; ++r) {
        for (int c = 0; c < mask.cols; ++c) {
            uchar v = mask.at<uchar>(r, c);
            fgMask.at<uchar>(r, c) =
                (v == cv::GC_FGD || v == cv::GC_PR_FGD) ? 255 : 0;
        }
    }

    // ----------------
    // Pre-blur background
    // ----------------
    cv::Mat blurred;
    int kernelSize = 21;
    cv::blur(src, blurred, cv::Size(kernelSize, kernelSize));

    // Output image initialized to original
    cv::Mat dst = src.clone();

    // -------------------------
    // Multi-threaded merging
    // -------------------------
    unsigned int numThreads = std::thread::hardware_concurrency();
    if (numThreads == 0) numThreads = 4;

    // Initialize semaphore (0 so all threads block)
    sem_init(&semStartBlur, 0, 0);

    std::vector<std::thread> workers;
    int rowsPerThread = src.rows / numThreads;
    for (unsigned int i = 0; i < numThreads; ++i) {
        int startRow = i * rowsPerThread;
        int endRow   = (i == numThreads - 1) ? src.rows : startRow + rowsPerThread;
        workers.emplace_back(blurRegion,
                             std::cref(src), std::cref(blurred),
                             std::cref(fgMask), std::ref(dst),
                             startRow, endRow);
    }

    // Release worker threads simultaneously
    for (unsigned int i = 0; i < numThreads; ++i) {
        sem_post(&semStartBlur);
    }

    // Wait for all threads to finish
    for (auto& t : workers) {
        t.join();
    }
    sem_destroy(&semStartBlur);

    // -------------------
    // Grayscale (optional)
    // -------------------
    if (useGray) {
        cv::Mat gray;
        cv::cvtColor(dst, gray, cv::COLOR_BGR2GRAY);
        if (!cv::imwrite(outputPath, gray)) {
            std::cerr << "Error: Failed to save grayscale to " << outputPath << "\n";
            return 1;
        }
        std::cout << "Saved grayscale image to " << outputPath << "\n";
    } else {
        if (!cv::imwrite(outputPath, dst)) {
            std::cerr << "Error: Failed to save image to " << outputPath << "\n";
            return 1;
        }
        std::cout << "Saved colored output to " << outputPath << "\n";
    }

    return 0;
}

