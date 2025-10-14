from skimage.measure import label, regionprops

def get_max_region(image):
    labeled_img = label(image)

    if labeled_img.max() == 0:
        return None
    
    return max(regionprops(labeled_img), key=lambda region: region.area)