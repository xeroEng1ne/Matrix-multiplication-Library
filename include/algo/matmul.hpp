#ifndef ALGO_MATMUL_HPP
#define ALGO_MATMUL_HPP

#include "../core/matrix.hpp"
#include <algorithm>

namespace core::algo{

// naive blocked multiply

template<NumericType T>
matrix<T> multiply_naive(const matrix<T>& A, const matrix<T>& B){
    if(A.cols()!=B.rows()){
        throw std::invalid_argument("Inner dimensions must match for multiply_naive");
    }

    sizeType m=A.rows();
    sizeType n=A.cols();
    sizeType p=B.cols();

    matrix<T> C(m,p,T{});
    for(sizeType i=0;i<m;i++){
        for(sizeType k=0;k<n;k++){
            T aik=A(i,k);
            for(sizeType j=0;j<p;j++){
                C(i,j)+=aik*B(k,j);
            }
        }
    }
    return C;
}

// --- blocked multiplication cache ---

template<NumericType T>
matrix<T> multiply_blocked(const matrix<T>& A, const matrix<T>& B, sizeType blockSize=64){
    if(A.cols()!=B.rows()){
        throw std::invalid_argument("Inner dimensions must match");
    }

    sizeType m=A.rows();
    sizeType n=A.cols();
    sizeType p=B.cols();

    matrix<T> C(m,p,T{});

    // ii -> rows of A/C
    // kk -> shared dim
    // jj -> cols B/C
    for(sizeType ii=0;ii<m;ii+=blockSize){
        sizeType iMax=std::min(ii+blockSize,m);

        for(sizeType kk=0;kk<n;kk+=blockSize){
            sizeType kMax=std::min(kk+blockSize,n);

            for(sizeType jj=0;jj<p;jj+=blockSize){
                sizeType jMax=std::min(jj+blockSize,p);

                for(sizeType i=ii;i<iMax;i++){
                    for(sizeType k=kk;k<kMax;k++){
                        T aik=A(i,k);
                        for(sizeType j=jj;j<jMax;j++){
                            C(i,j)+=aik*B(k,j);
                        }
                    }
                }
            }
        }
    }

    return C;
}

template<NumericType T>
matrix<T> multiply_auto(const matrix<T>& A,const matrix<T>& B,sizeType blockSize=64){
    const sizeType m=A.rows();
    const sizeType n=A.cols();
    const sizeType p=B.cols();

    sizeType maxDim=std::max({m,n,p});

    if(maxDim<=64){
        return multiply_naive<T>(A, B);
    }
    else{
        return multiply_blocked<T>(A,B,blockSize);
    }
}

} // namespace core::algo

#endif // ALGO_MATMUL_HPP
