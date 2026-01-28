"""
IP Camera Diagnostic Tool - Tests various camera URLs and endpoints.
Helps identify the correct streaming URL for your camera.
"""

import cv2
import sys
import time
from urllib.request import urlopen
import json

def test_camera_url(url, timeout=5):
    """Test if a camera URL is accessible."""
    print(f"\n  Testing: {url}")
    try:
        cap = cv2.VideoCapture(url)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        # Try to read a frame
        start_time = time.time()
        while time.time() - start_time < timeout:
            ret, frame = cap.read()
            if ret and frame is not None:
                h, w = frame.shape[:2]
                print(f"  ✓ SUCCESS! Resolution: {w}x{h}")
                cap.release()
                return True
            time.sleep(0.2)
        
        cap.release()
        print(f"  ✗ Failed - No frames received")
        return False
    except Exception as e:
        print(f"  ✗ Failed - {str(e)[:60]}")
        return False

def check_http_endpoint(url, timeout=3):
    """Check if HTTP endpoint is accessible."""
    print(f"\n  Testing: {url}")
    try:
        response = urlopen(url, timeout=timeout)
        print(f"  ✓ HTTP endpoint accessible (Status: {response.status})")
        return True
    except Exception as e:
        print(f"  ✗ HTTP endpoint failed - {str(e)[:60]}")
        return False

def main():
    print("=" * 70)
    print("IP CAMERA DIAGNOSTIC TOOL")
    print("=" * 70)
    
    camera_ip = "10.36.141.88"
    port = 8080
    
    print(f"\nTarget Camera: {camera_ip}:{port}")
    print("\nTesting various streaming endpoints...")
    
    # Common MJPEG endpoints
    mjpeg_urls = [
        f"http://{camera_ip}:{port}/video",
        f"http://{camera_ip}:{port}/mjpeg",
        f"http://{camera_ip}:{port}/stream",
        f"http://{camera_ip}:{port}/cam/mjpegstream",
        f"http://{camera_ip}:{port}/axis-cgi/mjpg/video.cgi",
        f"http://{camera_ip}:{port}/?action=stream",
        f"http://{camera_ip}:{port}/nphMotionJpeg",
    ]
    
    # Common RTSP endpoints
    rtsp_urls = [
        f"rtsp://{camera_ip}:554/stream",
        f"rtsp://{camera_ip}:554/live/ch0",
        f"rtsp://{camera_ip}:554/h264",
    ]
    
    print("\n" + "=" * 70)
    print("STEP 1: Testing HTTP/MJPEG Endpoints")
    print("=" * 70)
    
    working_mjpeg = []
    for url in mjpeg_urls:
        if test_camera_url(url, timeout=3):
            working_mjpeg.append(url)
    
    print("\n" + "=" * 70)
    print("STEP 2: Testing HTTP Connectivity")
    print("=" * 70)
    
    http_urls = [
        f"http://{camera_ip}:{port}/",
        f"http://{camera_ip}:{port}/cgi-bin/query.cgi?cmd=getDevInfo",
        f"http://{camera_ip}:{port}/api/status",
    ]
    
    for url in http_urls:
        check_http_endpoint(url, timeout=3)
    
    print("\n" + "=" * 70)
    print("STEP 3: Testing RTSP Endpoints (if supported)")
    print("=" * 70)
    
    working_rtsp = []
    for url in rtsp_urls:
        if test_camera_url(url, timeout=3):
            working_rtsp.append(url)
    
    print("\n" + "=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)
    
    if working_mjpeg:
        print(f"\n✓ Working MJPEG URLs found:")
        for url in working_mjpeg:
            print(f"  - {url}")
    else:
        print(f"\n✗ No working MJPEG URLs found")
    
    if working_rtsp:
        print(f"\n✓ Working RTSP URLs found:")
        for url in working_rtsp:
            print(f"  - {url}")
    else:
        print(f"\n✗ No working RTSP URLs found")
    
    if not working_mjpeg and not working_rtsp:
        print("\n" + "!" * 70)
        print("NO CAMERA ENDPOINTS FOUND!")
        print("!" * 70)
        print("\nPossible Solutions:")
        print("1. Check if camera IP and port are correct")
        print("2. Try accessing the camera in a web browser first:")
        print(f"   http://{camera_ip}:{port}")
        print("3. Check camera documentation for streaming endpoints")
        print("4. The camera might require authentication:")
        print(f"   http://user:password@{camera_ip}:{port}/video")
        print("5. Check network connectivity to the camera")
        print("\nTo test connectivity, try:")
        print(f"  curl http://{camera_ip}:{port}/")
        print(f"  telnet {camera_ip} {port}")
        return False
    
    print("\n" + "=" * 70)
    print("NEXT STEPS")
    print("=" * 70)
    
    if working_mjpeg:
        best_url = working_mjpeg[0]
        print(f"\nUse this command to start inference:")
        print(f"  python ip_camera_inference.py --camera-url {best_url}")
    elif working_rtsp:
        best_url = working_rtsp[0]
        print(f"\nUse this command to start inference:")
        print(f"  python ip_camera_inference.py --camera-url {best_url}")
    
    print("\n" + "=" * 70)
    
    return True

if __name__ == '__main__':
    main()
