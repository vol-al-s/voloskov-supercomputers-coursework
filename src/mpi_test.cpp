#include <mpi.h>
#include <iostream>

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank = 0;
    int size = 0;
    char processor[MPI_MAX_PROCESSOR_NAME];
    int name_length = 0;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    MPI_Get_processor_name(processor, &name_length);

    std::cout << "Rank: " << rank
              << ", Total processes: " << size
              << ", Node: " << processor
              << std::endl;

    MPI_Finalize();
    return 0;
}
