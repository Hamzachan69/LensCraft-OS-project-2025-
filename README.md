# LensCraft-OS-project-2025

# Multithreaded Portrait Mode (Background Blur)

This C++ application creates a "portrait mode" effect by isolating the main subject of an image and heavily blurring the background. It leverages OpenCV for image processing (specifically the GrabCut algorithm for segmentation) and standard C++ multithreading with POSIX semaphores for high-performance pixel manipulation.

## Features

* **Automated Subject Isolation:** Uses OpenCV's `GrabCut` to detect and extract the central subject of an image.
* **Multithreaded Performance:** Divides image processing across all available CPU cores using `std::thread`.
* **Synchronized Execution:** Implements POSIX semaphores to orchestrate thread deployment efficiently.
* **Optional Grayscale Output:** Includes a flag to convert the final processed image into grayscale.

## Prerequisites

To compile and run this project, you will need:
* **C++11** (or higher) compatible compiler (e.g., `g++`, `clang++`)
* **OpenCV 4.x** installed on your system
* A POSIX-compliant environment (Linux, macOS, or Windows via MinGW/WSL) for `semaphore.h` and `<thread>`.

## Compilation

You can compile the program using `g++` and `pkg-config` to link the OpenCV libraries automatically. Don't forget to link the `pthread` library.

```bash
g++ main.cpp -o background_blur $(pkg-config --cflags --libs opencv4) -pthread
