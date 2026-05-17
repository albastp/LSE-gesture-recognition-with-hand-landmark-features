using Pkg
function ensure_julia_package(pkg_name::String)
    try
        @eval using $(Symbol(pkg_name))
    catch
        Pkg.add(pkg_name)
        @eval using $(Symbol(pkg_name))
    end
end
ensure_julia_package("PyCall")
ensure_julia_package("Conda")
ensure_julia_package("DecisionTree")
ensure_julia_package("DataFrames")
ensure_julia_package("CSV")
ensure_julia_package("Printf")
using PyCall, Conda, DecisionTree, DataFrames, CSV, Printf
try
    pyimport("cv2")
catch
    Conda.add("opencv")
end
try
    pyimport("mediapipe")
catch
    Conda.add("mediapipe")
end
script_dir = @__DIR__
dataset_path = joinpath(script_dir, "..", "dataset", "landmarks_lse.csv")
model_path = joinpath(script_dir, "..", "models", "hand_landmarker.task")
if !isfile(dataset_path)
    println("Error: dataset/landmarks_lse.csv not found.")
    exit()
end
if !isfile(model_path)
    println("Error: models/hand_landmarker.task not found.")
    exit()
end
df = CSV.read(dataset_path, DataFrame)
inputs = Matrix(df[:, 1:63])
targets = Vector(df[:, :letra])
model = DecisionTree.DecisionTreeClassifier(max_depth=12)
DecisionTree.fit!(model, inputs, targets)
cv2 = pyimport("cv2")
mp = pyimport("mediapipe")
tasks_python = pyimport("mediapipe.tasks.python")
vision = pyimport("mediapipe.tasks.python.vision")
py"""
def extract_first_hand(results):
    if not results.hand_landmarks:
        return []
    return [(lm.x, lm.y, lm.z) for lm in results.hand_landmarks[0]]
"""
base_options = tasks_python.BaseOptions(model_asset_path=model_path)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE,
    num_hands=1,
    min_hand_detection_confidence=0.5
)
detector = vision.HandLandmarker.create_from_options(options)
CONNECTIONS = [
    (0,1), (1,2), (2,3), (3,4), (0,5), (5,6), (6,7), (7,8),
    (0,9), (9,10), (10,11), (11,12), (0,13), (13,14), (14,15), (15,16),
    (0,17), (17,18), (18,19), (19,20)
]
cap = cv2.VideoCapture(0)
if !pycall(cap.isOpened, Bool)
    println("Error: could not open camera.")
    exit()
end
while true
    ret, frame = pycall(cap.read, Tuple{Bool, PyObject})
    if !ret
        break
    end
    h, w, _ = frame.shape
    rgb_frame = pycall(cv2.cvtColor, PyObject, frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    results = detector.detect(image)
    landmarks = py"extract_first_hand(results)"[]
    if length(landmarks) == 21
        base_x, base_y, base_z = landmarks[0]
        scale = sqrt((landmarks[9][1] - base_x)^2 + (landmarks[9][2] - base_y)^2 + (landmarks[9][3] - base_z)^2)
        if scale < 1e-6
            scale = 1.0
        end
        points = []
        for lm in landmarks
            x = round(Int, lm[1] * w)
            y = round(Int, lm[2] * h)
            push!(points, (x, y))
        end
        for (a, b) in CONNECTIONS
            p1 = points[a+1]
            p2 = points[b+1]
            cv2.line(frame, p1, p2, (255, 0, 0), 2)
        end
    end
    cv2.imshow("LSE Real-Time", frame)
    if pycall(cv2.waitKey, Int, 1) & 0xFF == 27
        break
    end
end
cv2.destroyAllWindows()
