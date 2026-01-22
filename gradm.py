import tensorflow as tf
import numpy as np
import cv2
import matplotlib.pyplot as plt
from tensorflow import keras

class GradCAM:
    def __init__(self, model, layer_name=None):
        self.model = model
        self.layer_name = layer_name
        
        if self.layer_name is None:
            for layer in reversed(model.layers):
                if len(layer.output_shape) == 4:
                    self.layer_name = layer.name
                    break
        
        self.grad_model = tf.keras.models.Model(
            [model.inputs],
            [model.get_layer(self.layer_name).output, model.output]
        )
    
    def generate_heatmap(self, image, class_idx=None, eps=1e-8):
        """Generate Grad-CAM heatmap for an image"""
        with tf.GradientTape() as tape:
            inputs = tf.cast(image, tf.float32)
            conv_outputs, predictions = self.grad_model(inputs)
            
            if class_idx is None:
                class_idx = tf.argmax(predictions[0])
            
            loss = predictions[:, class_idx]
        
        grads = tape.gradient(loss, conv_outputs)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        
        conv_outputs = conv_outputs[0]
        heatmap = tf.reduce_mean(tf.multiply(pooled_grads, conv_outputs), axis=-1)
        
        heatmap = np.maximum(heatmap, 0)
        heatmap /= np.max(heatmap) + eps
        
        return heatmap.numpy()
    
    def overlay_heatmap(self, heatmap, image, alpha=0.5, colormap=cv2.COLORMAP_JET):
        """Overlay heatmap on original image"""
        heatmap = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
        heatmap = np.uint8(255 * heatmap)
        heatmap_colored = cv2.applyColorMap(heatmap, colormap)
        
        if len(image.shape) == 2 or image.shape[2] == 1:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        
        overlayed = cv2.addWeighted(image, 1 - alpha, heatmap_colored, alpha, 0)
        return cv2.cvtColor(overlayed, cv2.COLOR_BGR2RGB)

def create_gradcam_visualization(model, image, actual_label, predicted_label, confidence):
    """Create Grad-CAM visualization for a single image"""
    gradcam = GradCAM(model)
    
    # Preprocess image for model
    if image.shape[-1] == 1:
        image_rgb = np.repeat(image, 3, axis=-1)
    else:
        image_rgb = image
    
    image_batch = np.expand_dims(image_rgb, axis=0)
    
    # Generate heatmap
    heatmap = gradcam.generate_heatmap(image_batch)
    
    # Convert image to uint8 for visualization
    image_vis = (image_rgb * 255).astype(np.uint8)
    
    # Overlay heatmap
    overlayed = gradcam.overlay_heatmap(heatmap, image_vis)
    
    # Create visualization
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Original image
    axes[0].imshow(image_vis)
    axes[0].set_title(f'Original Image\nActual: {actual_label}')
    axes[0].axis('off')
    
    # Heatmap
    axes[1].imshow(heatmap, cmap='jet')
    axes[1].set_title('Grad-CAM Heatmap')
    axes[1].axis('off')
    
    # Overlay
    axes[2].imshow(overlayed)
    axes[2].set_title(f'Overlay\nPredicted: {predicted_label}\nConfidence: {confidence:.2%}')
    axes[2].axis('off')
    
    plt.tight_layout()
    return fig