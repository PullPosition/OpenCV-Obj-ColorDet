import numpy as np
import cv2 as cv
import os
import sys
import json

cap = cv.VideoCapture(0)

FILE_NAME = "colors.json"

#Opens a JSON file for pre-defined colors, if it exists
if os.path.exists(FILE_NAME):
	with open(FILE_NAME, "r", encoding="utf-8") as file:
		colors = json.load(file)
else:	#If JSON file doesn't exist, uses defaults

	#Pre-defined colors and their HSV values, values are given as such:
	#Hue: Ranges from 0 degrees to 360 degrees
	#Saturation and Value range from 0% to 100%
	colors = {
		"Red":    {"Hue": 0,   "Saturation": 100, "Value": 100},
		"Blue":   {"Hue": 240, "Saturation": 100, "Value": 100},
		"Green":  {"Hue": 120, "Saturation": 100, "Value": 50},
		"Yellow": {"Hue": 60,  "Saturation": 100, "Value": 100},
		"Gray":   {"Hue": 0,   "Saturation": 0,   "Value": 50},
		"Brown":  {"Hue": 40,  "Saturation": 100, "Value": 50},
		"Lime":   {"Hue": 160, "Saturation": 60,  "Value": 100},
}

#This function normalizes OpenCV HSV values into the notation used in the colors dict
def normalize_hsv(hue, saturation, value):
		hue = int((hue * 2))	#Hue is normalized from 0-180 degrees to 0-360 degrees
		saturation = int((saturation / 255) * 100)	#Saturation is normalized from a value from 0-255 to a percentage from 0-100%
		value = int((value / 255) * 100)	#Same process as saturation above
		return hue, saturation, value



#This function computes the bounds required to filter out a specific pre-established
#color as given in the colors dict above. The "-pad" values allow the user to filter
#out a specific range around each hue, saturation, and value 
def getColorRange(colorName, huePad=20, satPad=25, valPad=40):
	#This block obtains the HSV values for the given number
	color = colors[colorName]
	hue = color["Hue"]
	saturation = color["Saturation"]
	value = color["Value"]

	#Computes the upper and lower bounds for each value in HSV
	#Hue is computed by wrapping around from 0 degrees to 360 degrees
	#So if hue-huePad is -30, the actual value is 330 degrees
	hueUpper = ((hue + huePad) % 360) // 2
	hueLower = ((hue - huePad) % 360) // 2

	#Saturation and value are computed by converting from a percentage
	#to a value from 0-255
	satUpper = min(saturation + satPad, 100) * 255 // 100
	satLower = max(saturation - satPad, 0) * 255 // 100

	valUpper = min(value + valPad, 100) * 255 // 100
	valLower = max(value - valPad, 0) * 255 // 100

	upper_bound = np.array([hueUpper, satUpper, valUpper])
	lower_bound = np.array([hueLower, satLower, valLower])

	return upper_bound, lower_bound

#This function computes the bounds for a custom color
#All HSV values are computed as in getColorRange() function
def createBounds(hue, saturation, value, huePad=20, satPad=25, valPad=40):
	hueUpper = ((hue + huePad) % 360) // 2
	hueLower = ((hue - huePad) % 360) // 2

	satUpper = min(saturation + satPad, 100) * 255 // 100
	satLower = max(saturation - satPad, 0) * 255 // 100

	valUpper = min(value + valPad, 100) * 255 // 100
	valLower = max(value - valPad, 0) * 255 // 100

	upper_bound = np.array([hueUpper, satUpper, valUpper])
	lower_bound = np.array([hueLower, satLower, valLower])

	return upper_bound, lower_bound

img_hsv = None

#This function implements an event that allows the user to obtain the HSV values
#of the camera, in an area around the mouse
def getHSV(event, x, y, flags, param):
	global img_hsv
	#If left mouse is pressed, display the average HSV values within a square around the mouse pointer
	if (event == cv.EVENT_LBUTTONDOWN):
		h, w, _ = img_hsv.shape		#Gets the size of the image
		d = 2											#Size of the square
		y_start = max(0, y-2)			#Computes the square to be checked inside, bounds within the size of the frame
		y_end = min(h, y+d+1)
		x_start = max(0, x-2)
		x_end = min(w, x+d+1)


		hsv = img_hsv[y_start:y_end, x_start:x_end] #Creates a matrix filled with the acquired values
		avg_hsv = cv.mean(hsv)											#Computes the average of the hsv matrix
		vals = normalize_hsv(avg_hsv[0], avg_hsv[1], avg_hsv[2])	#Normalizes the values to the standard established in the colors dict
		print(f"HSV at ({x}, {y}): {vals}")	#Displays the computed HSV values to the user

#This function normalizes the RGB values of each pixel to account for changes in color due to lighting
def chromacityNormalization(image, alpha=1.0):
	img_float = image.astype(np.float32)

	channel_sum = np.sum(img_float, axis=2, keepdims=True)
	channel_sum[channel_sum == 0] = 1.0

	normalized_rgb = img_float / (channel_sum**alpha)

	#blended = cv.addWeighted(img_float, 1.0- alpha, normalized_rgb, 1 - alpha, 0)
	norm_rgb = cv.normalize(normalized_rgb, None, 0, 255, cv.NORM_MINMAX)

	#return (np.clip(blended, 0, 1) * 255).astype(np.uint8)
	#return blended.astype(np.uint8)
	return norm_rgb.astype(np.uint8)

#This function takes an image in BGR format, converts it to LAB format and
#normalizes contrast locally in the L channel and blurs the a and b channels
#to account for color fluctuations and noise
def blurLab(image, sigmaX=7):
	lab = cv.cvtColor(image, cv.COLOR_BGR2Lab)	#Converts the BGR image to the LAB color space
	l, a, b = cv.split(lab)	#Splits the image into each individual color space of L, A, and B

	clahe = cv.createCLAHE(clipLimit=2.5, tileGridSize=(8,8))
	l_norm = clahe.apply(l)

	#Blurs the a and b channels using a specified sigmaX value
	a_blurred = cv.GaussianBlur(a, (0, 0), sigmaX)
	b_blurred = cv.GaussianBlur(b, (0, 0), sigmaX)

	#Merges the modified channels back into one image and converts to HSV
	lab_smoothed = cv.merge([l_norm, a_blurred, b_blurred])	
	bgr_smoothed = cv.cvtColor(lab_smoothed, cv.COLOR_Lab2BGR)
	hsv_smoothed = cv.cvtColor(bgr_smoothed, cv.COLOR_BGR2HSV)

	return hsv_smoothed

def main():
	global img_hsv
	kSizeX = 9
	kSizeY = 9
	idx = 5

	alpha = 7.2
	frame_count = 0
	while True:
		frame_count += 1
		key = cv.waitKey(1) & 0xFF
		ret, frame = cap.read()
		cv.namedWindow("HSV")
		cv.setMouseCallback("HSV", getHSV)
		if not ret:
			print("Image not read")
			break

		if (frame_count % 500 == 0):
			print("Program Running")
			frame_count = 1

		frame = cv.flip(frame, 1)

		img_hsv = blurLab(frame, sigmaX=alpha)

		#blur = cv.GaussianBlur(frame, (kSizeX, kSizeY), 0)

		#img_hsv = cv.cvtColor(blur, cv.COLOR_BGR2HSV)

		#cv.imshow("HSV", img_hsv)
		#cv.imshow("Lab Smoothing", hsv_ready)

		
		""" # Adjust kernel size with 'z' and 'x' keys
		if (key == ord("z")):
			#kSizeX = max(1, kSizeX - 2)
			#kSizeY = max(1, kSizeY - 2)
			#print("Kernel size decreased to: ", kSizeX, kSizeY)
			print("Start idx: ", idx)
			idx = max(0, idx - 1)
			print("New idx: ", idx)
			alpha = alphas[idx]
			print("Alpha decreased to: ", alpha)
		elif (key == ord("x")):
			#kSizeX = min(31, kSizeX + 2)
			#kSizeY = min(31, kSizeY + 2)
			#print("Kernel size increased to: ", kSizeX, kSizeY)
			print("Start idx: ", idx)
			idx = min(len(alphas) - 1, idx + 1)
			print("New idx: ", idx)
			alpha = alphas[idx]
			print("Alpha increased to: ", alpha) """
			



		#cv.circle(img_hsv, (320, 240), 5, (0, 255, 0), -1)
		#cv.imshow("HSV", img_hsv)
		
		upper_bound, lower_bound = getColorRange("Green", 30, 40, 50)
		#upper_bound, lower_bound = createBounds(50, 60, 80, 15, 40, 30)


		if lower_bound[0] <= upper_bound[0]:
			mask = cv.inRange(img_hsv, lower_bound, upper_bound)
		else:
			min_bound = np.array([0, lower_bound[1], lower_bound[2]])
			msk1 = cv.inRange(img_hsv, min_bound, upper_bound)

			max_bound = np.array([179, upper_bound[1], upper_bound[2]])
			msk2 = cv.inRange(img_hsv, lower_bound, max_bound)

			mask = cv.bitwise_or(msk1, msk2)



		closeKernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (17, 17))
		openKernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))

		mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, closeKernel)
		mask = cv.morphologyEx(mask, cv.MORPH_OPEN, openKernel)

		num_labels, labels, stats, centroids = cv.connectedComponentsWithStats(mask, connectivity=8)

		result = cv.bitwise_and(frame, frame, mask=mask)

		

		for i in range(1, num_labels):
			x = stats[i, cv.CC_STAT_LEFT]
			y = stats[i, cv.CC_STAT_TOP]
			w = stats[i, cv.CC_STAT_WIDTH]
			h = stats[i, cv.CC_STAT_HEIGHT]
			area = stats[i, cv.CC_STAT_AREA]

			cX, cY = centroids[i]

			if area > 2000:
				cv.rectangle(result, (x, y), (x+w, y+h), (0, 255, 0), 2)

				cv.circle(result, (int(cX), int(cY)), 4, (0, 0, 255), -1)
				#print("Area: {}".format(area))


		cv.imshow("Mask", mask)
		cv.imshow("Filtered", result)


		if key == ord('q'): 
			break
		#idx += 1
		#if idx > 1000: idx = 0
	cap.release()
	cv.destroyAllWindows()

	with open(FILE_NAME, "w+", encoding="utf-8") as file:
		json.dump(colors, file)



if __name__ == "__main__":
	main()