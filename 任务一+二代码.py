import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import numpy as np
from geometry_msgs.msg import Point
from PIL import Image as PILImage, ImageDraw, ImageFont
import math

class RuneDetector(Node):
    def __init__(self):
        super().__init__('rune_detector')
        self.subscription = self.create_subscription(Image, '/camera/image_raw', self.image_callback, 10)
        self.publisher_ = self.create_publisher(Point, '/rune_target_pixels', 10)

        self.bridge = CvBridge()
        self.font = self._load_chinese_font()

        self.focal_length = 1100.0
        self.target_real_width = 0.15

        self.get_logger().info("视觉节点已启动 (多靶亮灯计数版)！")

    def _load_chinese_font(self, size=24):
        for path in [
            "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
        ]:
            try:
                return ImageFont.truetype(path, size)
            except IOError:
                continue
        return ImageFont.load_default()

    def draw_chinese_text(self, cv_img, text, pos, color=(0, 255, 0), font_size=24):
        pil_img = PILImage.fromarray(cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)
        if getattr(self.font, 'size', None) != font_size:
            self.font = self._load_chinese_font(font_size)
        pil_color = (color[2], color[1], color[0])
        bbox = draw.textbbox(pos, text, font=self.font)
        draw.rectangle([bbox[0]-4, bbox[1]-4, bbox[2]+4, bbox[3]+4], fill=(0, 0, 0))
        draw.text(pos, text, font=self.font, fill=pil_color)
        return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    def image_callback(self, msg):
        frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        h, w = frame.shape[:2]

        # 1. 找所有暗色黑盘
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        _, mask_dark = cv2.threshold(gray, 80, 255, cv2.THRESH_BINARY_INV)
        kernel = np.ones((5, 5), np.uint8)
        mask_dark = cv2.morphologyEx(mask_dark, cv2.MORPH_OPEN, kernel)

        contours_dark, _ = cv2.findContours(mask_dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        valid_targets = []

        for cnt in contours_dark:
            area = cv2.contourArea(cnt)
            if area < 1000:
                continue

            (cx, cy), radius = cv2.minEnclosingCircle(cnt)
            perimeter = cv2.arcLength(cnt, True)
            if perimeter == 0:
                continue
            circularity = 4 * np.pi * (area / (perimeter * perimeter))

            if cy < h * 0.8 and 30 < radius < 150 and circularity > 0.45:
                r_inner = int(radius * 0.8)
                x1, y1 = max(0, int(cx - r_inner)), max(0, int(cy - r_inner))
                x2, y2 = min(w, int(cx + r_inner)), min(h, int(cy + r_inner))

                if x2 > x1 and y2 > y1:
                    roi = frame[y1:y2, x1:x2]
                    hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
                    mask_blue = cv2.inRange(hsv_roi, np.array([100, 80, 100]), np.array([140, 255, 255]))
                    mask_cyan = cv2.inRange(hsv_roi, np.array([80, 80, 100]), np.array([100, 255, 255]))
                    light_pixels = cv2.countNonZero(cv2.bitwise_or(mask_blue, mask_cyan))

                    if light_pixels > 50:
                        valid_targets.append({
                            'cx': cx, 'cy': cy,
                            'radius': radius,
                            'light_pixels': light_pixels
                        })

        # 2. 按亮灯黑盘数量判定状态
        num_lit = len(valid_targets)

        if num_lit >= 2:
            state, status_text, draw_color = "ACTIVE", "已激活", (0, 0, 255)
        elif num_lit == 1:
            state, status_text, draw_color = "INACTIVE", "待激活", (0, 255, 255)
        else:
            state, status_text, draw_color = "UNKNOWN", "未识别", (128, 128, 128)

        # 3. 画出所有亮灯黑盘
        for t in valid_targets:
            cv2.circle(frame, (int(t['cx']), int(t['cy'])), int(t['radius']), draw_color, 2)
            cv2.line(frame, (int(t['cx'])-15, int(t['cy'])), (int(t['cx'])+15, int(t['cy'])), draw_color, 2)
            cv2.line(frame, (int(t['cx']), int(t['cy'])-15), (int(t['cx']), int(t['cy'])+15), draw_color, 2)

        # 4. 选半径最大的作为主目标发布距离
        if valid_targets:
            main_target = max(valid_targets, key=lambda x: x['radius'])
            cx, cy, radius = main_target['cx'], main_target['cy'], main_target['radius']

            raw_Z = (self.target_real_width * self.focal_length) / (radius * 2)
            if not hasattr(self, 'last_Z'):
                self.last_Z = raw_Z
            else:
                self.last_Z = self.last_Z * 0.8 + raw_Z * 0.2
            Z = self.last_Z

            X = (cx - w / 2.0) * Z / self.focal_length
            Y = (cy - h / 2.0) * Z / self.focal_length

            target_msg = Point()
            target_msg.x = float(X)
            target_msg.y = float(Y)
            target_msg.z = float(Z)
            self.publisher_.publish(target_msg)

            self.get_logger().info(
                f"[{state}] 亮灯靶数:{num_lit} | 半径:{radius:.0f}px | 发光像素:{main_target['light_pixels']} | 距离:{Z:.2f}m"
            )
        else:
            self.get_logger().info("[UNKNOWN] 未识别到亮灯黑盘")

        # 5. UI
        frame = self.draw_chinese_text(frame, f"状态: {status_text}", (20, 20), color=draw_color, font_size=28)
        frame = self.draw_chinese_text(frame, f"STATE: {state}", (20, 55), color=(255, 255, 255), font_size=20)
        frame = self.draw_chinese_text(frame, f"亮灯盘数: {num_lit}", (20, 85), color=(200, 200, 200), font_size=18)

        cv2.imshow("Real-time Detection", frame)
        cv2.waitKey(1)


def main(args=None):
    rclpy.init(args=args)
    node = RuneDetector()
    rclpy.spin(node)
    node.destroy_node()
    cv2.destroyAllWindows()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
