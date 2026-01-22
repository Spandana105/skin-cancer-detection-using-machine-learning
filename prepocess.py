import cv2
import numpy as np
from PIL import Image
import os

class ImagePreprocessor:
    def __init__(self, target_size=(224, 224)):
        self.target_size = target_size
        
    def preprocess_image(self, image_path):
        """Preprocess a single image"""
        # Load image
        if isinstance(image_path, str):
            image = cv2.imread(image_path)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            # Assume it's already a numpy array
            image = image_path
            
        # Resize image
        image = cv2.resize(image, self.target_size)
        
        # Normalize pixel values
        image = image.astype(np.float32) / 255.0
        
        # Apply data augmentation (for training)
        image = self.augment_image(image)
        
        return image
    
    def augment_image(self, image):
        """Apply data augmentation"""
        # Random rotation
        angle = np.random.uniform(-15, 15)
        image = self.rotate_image(image, angle)
        
        # Random flip
        if np.random.random() > 0.5:
            image = cv2.flip(image, 1)
            
        # Random brightness adjustment
        brightness = np.random.uniform(0.8, 1.2)
        image = image * brightness
        image = np.clip(image, 0, 1)
        
        return image
    
    def rotate_image(self, image, angle):
        """Rotate image by given angle"""
        height, width = image.shape[:2]
        center = (width // 2, height // 2)
        
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated_image = cv2.warpAffine(image, rotation_matrix, (width, height))
        
        return rotated_image
    
    def extract_lesion_features(self, image):
        """Extract features from skin lesion"""
        features = {}
        
        # Convert to grayscale for some features
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Color features
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        features['hue_mean'] = np.mean(hsv[:,:,0])
        features['saturation_mean'] = np.mean(hsv[:,:,1])
        features['value_mean'] = np.mean(hsv[:,:,2])
        
        # Texture features
        features['contrast'] = gray.std()
        features['entropy'] = self.calculate_entropy(gray)
        
        # Shape features (if lesion is segmented)
        features['asymmetry'] = self.calculate_asymmetry(gray)
        features['border_irregularity'] = self.calculate_border_irregularity(gray)
        
        return features
    
    def calculate_entropy(self, image):
        """Calculate image entropy"""
        histogram = cv2.calcHist([image], [0], None, [256], [0, 256])
        histogram = histogram.ravel() / histogram.sum()
        entropy = -np.sum(histogram * np.log2(histogram + 1e-7))
        return entropy
    
    def calculate_asymmetry(self, image):
        """Calculate lesion asymmetry"""
        # This is a simplified asymmetry calculation
        # In practice, you'd use proper segmentation
        binary = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)[1]
        
        # Calculate moments
        moments = cv2.moments(binary)
        
        if moments['mu00'] != 0:
            cx = moments['m10'] / moments['mu00']
            cy = moments['m01'] / moments['mu00']
            
            # Simplified asymmetry measure
            h, w = image.shape
            distance_from_center = np.sqrt((cx - w/2)**2 + (cy - h/2)**2)
            asymmetry = distance_from_center / (w/2)
            return asymmetry
        return 0.0
    
    def calculate_border_irregularity(self, image):
        """Calculate border irregularity"""
        edges = cv2.Canny(image, 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            contour = max(contours, key=cv2.contourArea)
            perimeter = cv2.arcLength(contour, True)
            area = cv2.contourArea(contour)
            
            if area > 0:
                # Circularity measure (1 for perfect circle, lower for irregular shapes)
                circularity = 4 * np.pi * area / (perimeter ** 2)
                irregularity = 1 - circularity
                return irregularity
        return 0.0