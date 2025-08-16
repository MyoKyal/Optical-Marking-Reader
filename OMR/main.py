
import cv2
import numpy as np
import utils

########################
path = "Test.png"
widthImg=500
heightImg=500
questions = 5
choices = 5
ans = [1,2,0,1,4]
#######################


img = cv2.imread(path)
###############################
img = cv2.resize(img,(widthImg,heightImg))
imgGray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
imgBlur= cv2.GaussianBlur(imgGray,(5,5),1)
imgCanny = cv2.Canny(imgBlur,10,50) # 4th canny image,

imgContours =img.copy()
imgBiggestContours =img.copy()
imgBlank = np.zeros_like(img)

imgFinal = img.copy()


#############################
#finding all contours
contours, hierarchy = cv2.findContours(imgCanny,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
cv2.drawContours(imgContours,contours,-1,(0,255,0),10)
#finding rectangles
rectCon = utils.rectContour(contours)
biggestContour = utils.getCornerPoints(rectCon[0])
gradePoints = utils.getCornerPoints(rectCon[1])
#rollPoints = utils.getCornerPoints(rectCon[3])#roll number


#print(biggestContour)

if biggestContour.size != 0 and gradePoints.size != 0:
    cv2.drawContours(imgBiggestContours,biggestContour,-1,(0,255,0),20)
    cv2.drawContours(imgBiggestContours, gradePoints, -1, (255, 0, 0), 20)
    #cv2.drawContours(imgBiggestContours, rollPoints, -1, (0, 0, 255), 20)
    biggestContour =  utils.reorder(biggestContour)
    gradePoints = utils.reorder(gradePoints)

    pt1 = np.float32(biggestContour)
    pt2 = np.float32([[0,0],[widthImg,0],[0,heightImg],[widthImg,heightImg]])
    matrix = cv2.getPerspectiveTransform(pt1,pt2)
    imgWarpColored = cv2.warpPerspective(img, matrix, (widthImg, heightImg))

    ptG1 = np.float32(gradePoints)
    ptG2 = np.float32([[0, 0], [325, 0], [0, 150], [325, 150]])
    matrixG = cv2.getPerspectiveTransform(ptG1, ptG2)
    imgGradeDisplay = cv2.warpPerspective(img, matrixG, (325, 150))

    #threshold
    imgWarpGray = cv2.cvtColor(imgWarpColored, cv2.COLOR_BGR2GRAY)  # CONVERT TO GRAYSCALE
    imgThresh = cv2.threshold(imgWarpGray, 170, 255, cv2.THRESH_BINARY_INV)[1]


    boxes = utils.splitBoxes(imgThresh)  # GET INDIVIDUAL BOXES
    #cv2.imshow("Split Test ", boxes[1])
    countR = 0
    countC = 0
    myPixelVal = np.zeros((questions, choices))  # TO STORE THE NON ZERO VALUES OF EACH BOX
    for image in boxes:
        # cv2.imshow(str(countR)+str(countC),image)
        totalPixels = cv2.countNonZero(image)
        myPixelVal[countR][countC] = totalPixels
        countC += 1
        if (countC == choices): countC = 0;countR += 1



    #finding index values of the marking
    myIndex = []
    for x in range (0, questions):
        arr = myPixelVal[x]
        #print("Arr", arr)
        myIndexVal = np.where(arr==np.amax(arr))
        #print(myIndexVal[0])
        myIndex.append(myIndexVal[0][0])


    #grading
    grading =[]
    for x in range(0,questions):
        if ans[x] == myIndex[x]:
            grading.append(1)
        else: grading.append(0)
    #print(grading)
    score = (sum(grading)/questions) * 100 # percentage

    #diplaying answers
    imgResult = imgWarpColored.copy()
    imgResult = utils.showAnswers(imgResult, myIndex, grading, ans, questions, choices)
    imgRawDrawing = np.zeros_like(imgWarpColored)
    imgRawDrawing = utils.showAnswers(imgRawDrawing, myIndex, grading, ans, questions, choices)

    invMatrix = cv2.getPerspectiveTransform(pt2, pt1)
    imgInvWarp = cv2.warpPerspective(imgRawDrawing, invMatrix, (widthImg, heightImg))

    imgRawGrade = np.zeros_like(imgGradeDisplay)
    cv2.putText(imgRawGrade,str(int(score))+"%",(60,100),cv2.FONT_HERSHEY_COMPLEX,3,(0,255,255),3)
    invMatrixG = cv2.getPerspectiveTransform(ptG2, ptG1)
    imgInvGrade = cv2.warpPerspective(imgRawGrade, invMatrixG, (widthImg, heightImg))



    imgFinal = cv2.addWeighted(imgFinal,1,imgInvWarp,1,0)
    imgFinal = cv2.addWeighted(imgFinal, 1, imgInvGrade, 1, 0)


    #print(cv2.countNonZero(boxes[1]),cv2.countNonZero(boxes[2])) #pixels compare
    #cv2.imshow('test',boxes[2])
    #cv2.imshow("Grade",imgGradeDisplay)




################################

imageArray = ([img,imgGray,imgBlur,imgCanny],
              [imgContours,imgBiggestContours,imgWarpColored,imgThresh],
              [imgResult,imgRawDrawing,imgInvWarp,imgFinal])

lables = [["Original","Gray","Blur","Canny"],
          ["Contours","BiggestContours","Wrap","Threshold"],
          ["Result","Raw Drawing","Inv Wrap","Final"]]
imgStacked =utils.stackImages(imageArray,0.3,lables) #from utils


cv2.imshow("Final Result: ",imgFinal)
cv2.imshow("Stack Images",imgStacked)
cv2.waitKey(0)