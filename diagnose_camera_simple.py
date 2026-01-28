"""
IP Camera Diagnostic Tool - Tests camera connectivity without OpenCV.
Helps identify the correct streaming URL for your camera.
"""

import urllib.request
import urllib.error
import socket
import sys
import time

def test_url_basic(url, timeout=5):
    """Test basic HTTP connectivity to URL."""
    print(f"  Testing: {url}")
    try:
        req = urllib.request.Request(url)
        response = urllib.request.urlopen(req, timeout=timeout)
        content_type = response.headers.get('Content-Type', 'unknown')
        print(f"  ✓ SUCCESS! Content-Type: {content_type}")
        return True
    except urllib.error.HTTPError as e:
        print(f"  ✗ HTTP Error {e.code}")
        return False
    except urllib.error.URLError as e:
        print(f"  ✗ Connection Error: {str(e)[:60]}")
        return False
    except socket.timeout:
        print(f"  ✗ Timeout (camera not responding)")
        return False
    except Exception as e:
        print(f"  ✗ Failed: {str(e)[:60]}")
        return False

def test_port_open(host, port, timeout=3):
    """Test if port is open on host."""
    print(f"\n  Testing connection to {host}:{port}...")
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    try:
        result = sock.connect_ex((host, port))
        sock.close()
        if result == 0:
            print(f"  ✓ Port {port} is OPEN")
            return True
        else:
            print(f"  ✗ Port {port} is CLOSED")
            return False
    except socket.error as e:
        print(f"  ✗ Error: {e}")
        return False

def main():
    print("=" * 70)
    print("IP CAMERA DIAGNOSTIC TOOL")
    print("=" * 70)
    
    camera_ip = "10.36.141.88"
    port = 8080
    
    print(f"\nTarget Camera: {camera_ip}:{port}")
    
    print("\n" + "=" * 70)
    print("STEP 1: Testing Network Connectivity")
    print("=" * 70)
    
    # Test if port is reachable
    port_open = test_port_open(camera_ip, port)
    
    if not port_open:
        print("\n" + "!" * 70)
        print("PORT NOT REACHABLE!")
        print("!" * 70)
        print(f"\nThe port {port} on {camera_ip} is not reachable.")
        print("\nPossible reasons:")
        print("1. Camera is offline or IP is incorrect")
        print("2. Camera is not accessible from this network")
        print("3. Firewall is blocking the connection")
        print("4. Wrong port number")
        print("\nTroubleshooting:")
        print(f"  - Check if camera IP is correct: {camera_ip}")
        print(f"  - Verify camera port is: {port}")
        print("  - Check your network connection to the camera")
        print("  - Access the camera in a web browser if possible:")
        print(f"    http://{camera_ip}:{port}")
        return False
    
    print("\n" + "=" * 70)
    print("STEP 2: Testing HTTP Endpoints")
    print("=" * 70)
    
    # Common endpoints
    endpoints = [
        "/video",
        "/mjpeg",
        "/stream",
        "/",
        "/cam/mjpegstream",
        "/axis-cgi/mjpg/video.cgi",
        "/?action=stream",
        "/nphMotionJpeg",
    ]
    
    working_urls = []
    
    for endpoint in endpoints:
        url = f"http://{camera_ip}:{port}{endpoint}"
        if test_url_basic(url, timeout=3):
            working_urls.append(url)
        time.sleep(0.5)
    
    print("\n" + "=" * 70)
    print("STEP 3: Testing Authentication")
    print("=" * 70)
    
    # Common default credentials
    credentials = [
        ("admin", "admin"),
        ("admin", "12345"),
        ("admin", "123456"),
        ("root", "admin"),
        ("root", "12345"),
    ]
    
    auth_urls = []
    
    for username, password in credentials:
        url = f"http://{username}:{password}@{camera_ip}:{port}/video"
        print(f"  Trying: {username}:{password}...")
        try:
            req = urllib.request.Request(url)
            response = urllib.request.urlopen(req, timeout=3)
            content_type = response.headers.get('Content-Type', 'unknown')
            print(f"  ✓ SUCCESS with credentials!")
            auth_urls.append(url)
            break
        except:
            pass
    
    print("\n" + "=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)
    
    if working_urls or auth_urls:
        print(f"\n✓ Working Camera URLs found:")
        all_urls = working_urls + auth_urls
        for i, url in enumerate(all_urls, 1):
            print(f"  {i}. {url}")
        
        print("\n" + "=" * 70)
        print("NEXT STEPS")
        print("=" * 70)
        best_url = all_urls[0]
        print(f"\nUse this command to start inference:")
        print(f"  python ip_camera_inference.py --camera-url '{best_url}'")
    else:
        print("\n" + "!" * 70)
        print("NO WORKING ENDPOINTS FOUND!")
        print("!" * 70)
        print("\nThe camera is reachable but standard endpoints don't work.")
        print("\nPossible Solutions:")
        print("1. Check camera documentation for custom streaming path")
        print("2. Try accessing in web browser to find the correct URL:")
        print(f"   http://{camera_ip}:{port}")
        print("3. Try different port numbers (typically 80, 8080, 8081, 554 for RTSP)")
        print("4. Check if camera requires authentication")
        print("\nCommon camera brands and their default paths:")
        print("  - Hikvision: /ISAPI/Streaming/Channels/101/Picture")
        print("  - Axis: /axis-cgi/mjpg/video.cgi")
        print("  - D-Link: /video/mjpg.cgi")
        print("  - Uniview: /streaming/channels/1")
        print("  - Dahua: /mjpg/video.mjpg")
    
    print("\n" + "=" * 70)

if __name__ == '__main__':
    main()
