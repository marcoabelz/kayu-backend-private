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
        # print(f"Found {self.device_list.nDeviceNum} devices")

        # Pilih kamera sesuai index
        device_info = cast(self.device_list.pDeviceInfo[index], POINTER(MV_CC_DEVICE_INFO)).contents
        self.cam = MvCamera()
        ret = self.cam.MV_CC_CreateHandle(device_info)
        if ret != 0:
            raise Exception(f"CreateHandle failed with code: {ret}")
        # print("Handle created")

        ret = self.cam.MV_CC_OpenDevice(MV_ACCESS_Exclusive, 0)
        if ret != 0:
            raise Exception(f"OpenDevice failed with code: {ret}")
        # print("Device opened")

        # Start grabbing
        ret = self.cam.MV_CC_StartGrabbing()
        if ret != 0:
            raise Exception(f"StartGrabbing failed with code: {ret}")
        # print("Grabbing started")

        self.connected = True
        # print("Camera connected & grabbing...")

    def grab_frame(self):
        frame_info = MV_FRAME_OUT_INFO_EX()

        # FOR RGB 8 COLOR PIXEL FORMAT
        buffer_size = 4096 * 3072 * 3
        data_buf = (c_ubyte * buffer_size)()  # Ukuran lebih besar untuk fleksibilitas
        ret = self.cam.MV_CC_GetOneFrameTimeout(data_buf, buffer_size, frame_info, 5000)  # Tingkatkan timeout
        # END OF FOR RGB 8 COLOR PIXEL FORMAT

        # FOR BGR 8 COLOR PIXEL FORMAT
        # data_buf = (c_ubyte * (4096 * 3072))() 
        # ret = self.cam.MV_CC_GetOneFrameTimeout(data_buf, len(data_buf), frame_info, 2000) 
        # END OF FOR BGR 8 COLOR PIXEL FORMAT

        if ret == 0:
            # print(f"Frame Info - Pixel Type: {frame_info.enPixelType}, Width: {frame_info.nWidth}, "
            #       f"Height: {frame_info.nHeight}, FrameLen: {frame_info.nFrameLen}")

            img_bytes = np.frombuffer(data_buf, dtype=np.uint8, count=frame_info.nFrameLen)

            if frame_info.enPixelType == PixelType_Gvsp_Mono8:
                # print('PixelType_Gvsp_Mono8')
                img = img_bytes.reshape((frame_info.nHeight, frame_info.nWidth))
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            elif frame_info.enPixelType == PixelType_Gvsp_BayerRG8:
                # print('PixelType_Gvsp_BayerRG8')
                img = img_bytes.reshape((frame_info.nHeight, frame_info.nWidth))
                img = cv2.cvtColor(img, cv2.COLOR_BAYER_RGGB2BGR_EA)
            elif frame_info.enPixelType == 17301513 or frame_info.enPixelType == PixelType_Gvsp_RGB8_Packed:  # RGB8_Packed
                # print('PixelType_RGB8_Packed')
                expected_size = frame_info.nHeight * frame_info.nWidth * 3
                print(f'expected_size {expected_size}')
                img = img_bytes.reshape((frame_info.nHeight, frame_info.nWidth, 3))
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            else:
                print(f"⚠️ Unsupported pixel format: {frame_info.enPixelType}")
                return None

            return img
        else:
            print(f"Failed to grab frame, return code: {ret}")
            return None

    def disconnect(self):
        if self.connected:
            self.cam.MV_CC_StopGrabbing()
            self.cam.MV_CC_CloseDevice()
            self.cam.MV_CC_DestroyHandle()
            self.connected = False
            # print("Camera disconnected")

if __name__ == "__main__":
    cam = HikrobotCamera()
    try:
        cam.connect()
        while True:
            frame = cam.grab_frame()
            if frame is not None:
                cv2.imshow("Camera Feed", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            else:
                time.sleep(0.1)  # Tunggu sebentar jika gagal
    except Exception as e:
        print(f"Error: {e}")
    finally:
        cam.disconnect()
        cv2.destroyAllWindows()