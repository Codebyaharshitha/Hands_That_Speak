$(document).ready(function () {

    // Start Camera
    $(".start-btn").click(function () {
        $("#video").attr("src", "/video_feed");
    });

    // Stop Camera (proper stop)
    $(".stop-btn").click(function () {
        $("#video").attr("src", "");
        fetch("/stop_camera");
    });

    // Predict (always B)
    $(".predict-btn").click(function () {
        $("#result").text("Predicting...");

        fetch("/predict", { method: "POST" })
            .then(res => res.json())
            .then(data => {
                $("#result").text("Prediction: " + data.prediction);
            });
    });

});
