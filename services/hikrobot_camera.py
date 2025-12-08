import time
from ctypes import *

import cv2
import numpy as np
from MvImport.MvCameraControl_class import MV_CC_DEVICE_INFO  # type: ignore
from MvImport.MvCameraControl_class import \
    MV_CC_DEVICE_INFO_LIST  # type: ignore
from MvImport.MvCameraControl_class import MV_FRAME_OUT_INFO_EX  # type: ignore
from MvImport.MvCameraControl_class import MV_GIGE_DEVICE  # type: ignore
from MvImport.MvCameraControl_class import MV_USB_DEVICE  # type: ignore
from MvImport.MvCameraControl_class import MV_ACCESS_Exclusive  # type: ignore
from MvImport.MvCameraControl_class import \
    PixelType_Gvsp_BayerRG8  # type: ignore
from MvImport.MvCameraControl_class import PixelType_Gvsp_Mono8  # type: ignore
from MvImport.MvCameraControl_class import \
    PixelType_Gvsp_RGB8_Packed  # type: ignore
from MvImport.MvCameraControl_class import MvCamera


class HikrobotCamera:
    def __init__(self):
        self.device_list = MV_CC_DEVICE_INFO_LIST()
        self.cam = MvCamera()
        self.connected = False

    def connect(self, index=0):
        ret = MvCamera.MV_CC_EnumDevices(MV_GIGE_DEVICE | MV_USB_DEVICE, self.device_list)
        if ret != 0 or self.device_list.nDeviceNum == 0:
            raise Exception(f"No camera found, return code: {ret}")
        print(f"[INFO] Found {self.device_list.nDeviceNum} device(s)")

        device_info = cast(self.device_list.pDeviceInfo[index], POINTER(MV_CC_DEVICE_INFO)).contents
        self.cam = MvCamera()
        ret = self.cam.MV_CC_CreateHandle(device_info)
        if ret != 0:
            raise Exception(f"CreateHandle failed with code: {ret}")
        print("[INFO] Camera handle created")

        ret = self.cam.MV_CC_OpenDevice(MV_ACCESS_Exclusive, 0)
        if ret != 0:
            raise Exception(f"OpenDevice failed with code: {ret}")
        print("[INFO] Camera device opened")

        ret = self.cam.MV_CC_StartGrabbing()
        if ret != 0:
            raise Exception(f"StartGrabbing failed with code: {ret}")
        print("[INFO] Camera started grabbing")

        self.connected = True

    def grab_frame(self):
        frame_info = MV_FRAME_OUT_INFO_EX()
        buffer_size = 4096 * 3072 * 3  # fleksibel, RGB max
        data_buf = (c_ubyte * buffer_size)()

        ret = self.cam.MV_CC_GetOneFrameTimeout(data_buf, buffer_size, frame_info, 5000)
        if ret != 0:
            print(f"[WARN] Failed to grab frame, return code: {ret}")
            return None

        img_bytes = np.frombuffer(data_buf, dtype=np.uint8, count=frame_info.nFrameLen)

        if frame_info.enPixelType == PixelType_Gvsp_Mono8:
            # print("[INFO] Decoding Mono8 → BGR")
            img = img_bytes.reshape((frame_info.nHeight, frame_info.nWidth))
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

        elif frame_info.enPixelType == PixelType_Gvsp_BayerRG8:
            # print("[INFO] Decoding BayerRG8 → BGR (EA)")
            img = img_bytes.reshape((frame_info.nHeight, frame_info.nWidth))
            img = cv2.cvtColor(img, cv2.COLOR_BAYER_RGGB2BGR_EA)

        elif frame_info.enPixelType == 17301513 or frame_info.enPixelType == PixelType_Gvsp_RGB8_Packed:
            # print("[INFO] Decoding RGB8_Packed → BGR")
            expected_size = frame_info.nHeight * frame_info.nWidth * 3
            if frame_info.nFrameLen != expected_size:
                print(f"[WARN] Frame size mismatch: expected={expected_size}, got={frame_info.nFrameLen}")
            img = img_bytes.reshape((frame_info.nHeight, frame_info.nWidth, 3))
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

        else:
            print(f"[ERROR] Unsupported pixel format: {frame_info.enPixelType}")
            return None

        return img

    def disconnect(self):
        if self.connected:
            self.cam.MV_CC_StopGrabbing()
            self.cam.MV_CC_CloseDevice()
            self.cam.MV_CC_DestroyHandle()
            self.connected = False
            print("[INFO] Camera disconnected")


if __name__ == "__main__":
    cam = HikrobotCamera()
    try:
        cam.connect()

        frame_count = 0
        start_time = time.time()

        while True:
            frame = cam.grab_frame()
            if frame is not None:
                frame_count += 1

                # Hitung FPS tiap 30 frame
                if frame_count % 30 == 0:
                    elapsed = time.time() - start_time
                    fps = frame_count / elapsed
                    print(f"[PERF] FPS: {fps:.2f}")
                    frame_count = 0
                    start_time = time.time()

                cv2.imshow("Camera Feed", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            else:
                time.sleep(0.1)

    except Exception as e:
        print(f"[EXCEPTION] {e}")
    finally:
        cam.disconnect()
        cv2.destroyAllWindows()
