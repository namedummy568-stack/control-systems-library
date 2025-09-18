#include <iostream>
#include <vector>
#include <Eigen/Dense> // Assuming Eigen library for matrix operations

// Define the state transition matrix (A), control input matrix (B),
// observation matrix (H), process noise covariance (Q), and
// measurement noise covariance (R).

// A: State transition matrix (predicts next state from current state)
// For a constant velocity model:
// [1 dt 0  0 ]
// [0 1  0  0 ]
// [0 0  1 dt]
// [0 0  0  1 ]

// B: Control input matrix (relates control input to state change)
// For no control input, this can be a zero matrix or omitted.

// H: Observation matrix (relates state to measurement)
// For direct measurement of position:
// [1 0 0 0]
// [0 0 1 0]

// Q: Process noise covariance matrix (uncertainty in the model itself)
// Represents noise from unmodeled accelerations, etc.

// R: Measurement noise covariance matrix (uncertainty in the sensor readings)
// Represents sensor inaccuracies.

// P: Error covariance matrix (uncertainty in the state estimate)
// This matrix is updated at each step.

class KalmanFilter {
public:
    // Constructor
    KalmanFilter(
        const Eigen::MatrixXd& A,
        const Eigen::MatrixXd& H,
        const Eigen::MatrixXd& Q,
        const Eigen::MatrixXd& R,
        const Eigen::MatrixXd& P)
        : A_(A), H_(H), Q_(Q), R_(R), P_(P), I_(Eigen::MatrixXd::Identity(A.rows(), A.rows()))
    {
        x_ = Eigen::VectorXd::Zero(A.rows()); // Initialize state vector to zeros
    }

    // Prediction step
    void predict() {
        x_ = A_ * x_; // Predict next state
        P_ = A_ * P_ * A_.transpose() + Q_; // Predict next error covariance
    }

    // Update step
    void update(const Eigen::VectorXd& z) {
        Eigen::VectorXd y = z - H_ * x_; // Measurement residual
        Eigen::MatrixXd S = H_ * P_ * H_.transpose() + R_; // Residual covariance
        Eigen::MatrixXd K = P_ * H_.transpose() * S.inverse(); // Kalman gain

        x_ = x_ + K * y; // Update state estimate
        P_ = (I_ - K * H_) * P_; // Update error covariance
    }

    // Get the current state estimate
    Eigen::VectorXd getState() const {
        return x_;
    }

private:
    Eigen::MatrixXd A_; // State transition matrix
    Eigen::MatrixXd H_; // Observation matrix
    Eigen::MatrixXd Q_; // Process noise covariance
    Eigen::MatrixXd R_; // Measurement noise covariance
    Eigen::MatrixXd P_; // Error covariance matrix
    Eigen::MatrixXd I_; // Identity matrix

    Eigen::VectorXd x_; // State vector
};

int main() {
    // Example usage:
    // Define system parameters
    double dt = 0.1; // Time step

    // State Transition Matrix (A) - Constant velocity model
    Eigen::MatrixXd A(4, 4);
    A << 1, dt, 0, 0,
         0, 1,  0, 0,
         0, 0,  1, dt,
         0, 0,  0, 1;

    // Observation Matrix (H) - Measure position (x, y)
    Eigen::MatrixXd H(2, 4);
    H << 1, 0, 0, 0,
         0, 0, 1, 0;

    // Process Noise Covariance (Q) - Tune this based on system dynamics
    Eigen::MatrixXd Q(4, 4);
    Q << 0.01, 0.01, 0,    0,
         0.01, 0.01, 0,    0,
         0,    0,    0.01, 0.01,
         0,    0,    0.01, 0.01;

    // Measurement Noise Covariance (R) - Tune this based on sensor accuracy
    Eigen::MatrixXd R(2, 2);
    R << 0.1, 0,
         0,   0.1;

    // Initial Error Covariance (P) - High uncertainty initially
    Eigen::MatrixXd P(4, 4);
    P << 1, 0, 0, 0,
         0, 1, 0, 0,
         0, 0, 1, 0,
         0, 0, 0, 1;

    // Create Kalman Filter object
    KalmanFilter kf(A, H, Q, R, P);

    // Simulate sensor measurements
    std::vector<Eigen::VectorXd> measurements = {
        (Eigen::VectorXd(2) << 0.1, 0.1).finished(),
        (Eigen::VectorXd(2) << 0.2, 0.2).finished(),
        (Eigen::VectorXd(2) << 0.3, 0.3).finished(),
        (Eigen::VectorXd(2) << 0.4, 0.4).finished(),
        (Eigen::VectorXd(2) << 0.5, 0.5).finished()
    };

    std::cout << "Kalman Filter Simulation:" << std::endl;
    for (size_t i = 0; i < measurements.size(); ++i) {
        kf.predict();
        kf.update(measurements[i]);
        std::cout << "Step " << i + 1 << ":" << std::endl;
        std::cout << "  Measurement: " << measurements[i].transpose() << std::endl;
        std::cout << "  Estimated State (x, vx, y, vy): " << kf.getState().transpose() << std::endl;
    }

    return 0;
}
