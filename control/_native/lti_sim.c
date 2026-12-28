#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <stdlib.h>
#include <string.h>

static PyObject* simulate_discrete_ss(PyObject* self, PyObject* args) {
    PyObject *Ad_obj, *Bd_obj, *C_obj, *D_obj, *U_obj, *X0_obj;
    if (!PyArg_ParseTuple(args, "OOOOOO", &Ad_obj, &Bd_obj, &C_obj, &D_obj, &U_obj, &X0_obj)) {
        return NULL;
    }

    PyArrayObject* Ad = (PyArrayObject*)PyArray_FROM_OTF(Ad_obj, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
    PyArrayObject* Bd = (PyArrayObject*)PyArray_FROM_OTF(Bd_obj, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
    PyArrayObject* C  = (PyArrayObject*)PyArray_FROM_OTF(C_obj,  NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
    PyArrayObject* D  = (PyArrayObject*)PyArray_FROM_OTF(D_obj,  NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
    PyArrayObject* U  = (PyArrayObject*)PyArray_FROM_OTF(U_obj,  NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
    PyArrayObject* X0 = (PyArrayObject*)PyArray_FROM_OTF(X0_obj, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);

    if (!Ad || !Bd || !C || !D || !U || !X0) {
        Py_XDECREF(Ad); Py_XDECREF(Bd); Py_XDECREF(C);
        Py_XDECREF(D);  Py_XDECREF(U);  Py_XDECREF(X0);
        return NULL;
    }

    npy_intp n = PyArray_DIM(Ad, 0);
    npy_intp m = PyArray_DIM(U, 0);
    npy_intp N = PyArray_DIM(U, 1);
    npy_intp p = PyArray_DIM(C, 0);

    npy_intp y_dims[2] = {p, N};
    npy_intp x_dims[2] = {n, N};
    PyArrayObject* Y = (PyArrayObject*)PyArray_SimpleNew(2, y_dims, NPY_FLOAT64);
    PyArrayObject* X = (PyArrayObject*)PyArray_SimpleNew(2, x_dims, NPY_FLOAT64);
    if (!Y || !X) {
        Py_XDECREF(Y); Py_XDECREF(X);
        Py_DECREF(Ad); Py_DECREF(Bd); Py_DECREF(C);
        Py_DECREF(D);  Py_DECREF(U);  Py_DECREF(X0);
        return NULL;
    }

    const double* Ad_ptr = (const double*)PyArray_DATA(Ad);
    const double* Bd_ptr = (const double*)PyArray_DATA(Bd);
    const double* C_ptr  = (const double*)PyArray_DATA(C);
    const double* D_ptr  = (const double*)PyArray_DATA(D);
    const double* U_ptr  = (const double*)PyArray_DATA(U);
    const double* X0_ptr = (const double*)PyArray_DATA(X0);
    double* Y_ptr = (double*)PyArray_DATA(Y);
    double* X_ptr = (double*)PyArray_DATA(X);

    double* x_curr = (double*)malloc((size_t)(n > 0 ? n : 1) * sizeof(double));
    double* x_next = (double*)malloc((size_t)(n > 0 ? n : 1) * sizeof(double));
    if (!x_curr || !x_next) {
        free(x_curr); free(x_next);
        Py_DECREF(Y); Py_DECREF(X);
        Py_DECREF(Ad); Py_DECREF(Bd); Py_DECREF(C);
        Py_DECREF(D);  Py_DECREF(U);  Py_DECREF(X0);
        return PyErr_NoMemory();
    }

    if (n > 0) {
        memcpy(x_curr, X0_ptr, (size_t)n * sizeof(double));
    }

    for (npy_intp k = 0; k < N; ++k) {
        /* Store current state */
        for (npy_intp i = 0; i < n; ++i) {
            X_ptr[i * N + k] = x_curr[i];
        }

        /* y_k = C x_k + D u_k */
        for (npy_intp i = 0; i < p; ++i) {
            double acc = 0.0;
            const double* C_row = C_ptr + i * n;
            for (npy_intp j = 0; j < n; ++j) {
                acc += C_row[j] * x_curr[j];
            }
            const double* D_row = D_ptr + i * m;
            for (npy_intp j = 0; j < m; ++j) {
                acc += D_row[j] * U_ptr[j * N + k];
            }
            Y_ptr[i * N + k] = acc;
        }

        /* x_{k+1} = Ad x_k + Bd u_k */
        if (k + 1 < N && n > 0) {
            for (npy_intp i = 0; i < n; ++i) {
                double acc = 0.0;
                const double* Ad_row = Ad_ptr + i * n;
                for (npy_intp j = 0; j < n; ++j) {
                    acc += Ad_row[j] * x_curr[j];
                }
                const double* Bd_row = Bd_ptr + i * m;
                for (npy_intp j = 0; j < m; ++j) {
                    acc += Bd_row[j] * U_ptr[j * N + k];
                }
                x_next[i] = acc;
            }
            memcpy(x_curr, x_next, (size_t)n * sizeof(double));
        }
    }

    free(x_curr);
    free(x_next);
    Py_DECREF(Ad); Py_DECREF(Bd); Py_DECREF(C);
    Py_DECREF(D);  Py_DECREF(U);  Py_DECREF(X0);

    PyObject* res = PyTuple_New(2);
    PyTuple_SET_ITEM(res, 0, (PyObject*)Y);
    PyTuple_SET_ITEM(res, 1, (PyObject*)X);
    return res;
}

static PyObject* simulate_tv_ss(PyObject* self, PyObject* args) {
    PyObject *Ad_obj, *Bd_obj, *C_obj, *D_obj, *U_obj, *X0_obj;
    if (!PyArg_ParseTuple(args, "OOOOOO", &Ad_obj, &Bd_obj, &C_obj, &D_obj, &U_obj, &X0_obj)) {
        return NULL;
    }

    PyArrayObject* Ad_seq = (PyArrayObject*)PyArray_FROM_OTF(Ad_obj, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
    PyArrayObject* Bd_seq = (PyArrayObject*)PyArray_FROM_OTF(Bd_obj, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
    PyArrayObject* C  = (PyArrayObject*)PyArray_FROM_OTF(C_obj,  NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
    PyArrayObject* D  = (PyArrayObject*)PyArray_FROM_OTF(D_obj,  NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
    PyArrayObject* U  = (PyArrayObject*)PyArray_FROM_OTF(U_obj,  NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
    PyArrayObject* X0 = (PyArrayObject*)PyArray_FROM_OTF(X0_obj, NPY_FLOAT64, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);

    if (!Ad_seq || !Bd_seq || !C || !D || !U || !X0) {
        Py_XDECREF(Ad_seq); Py_XDECREF(Bd_seq); Py_XDECREF(C);
        Py_XDECREF(D);      Py_XDECREF(U);      Py_XDECREF(X0);
        return NULL;
    }

    npy_intp n = PyArray_DIM(Ad_seq, 1);
    npy_intp m = PyArray_DIM(U, 0);
    npy_intp N = PyArray_DIM(U, 1);
    npy_intp p = PyArray_DIM(C, 0);

    npy_intp y_dims[2] = {p, N};
    npy_intp x_dims[2] = {n, N};
    PyArrayObject* Y = (PyArrayObject*)PyArray_SimpleNew(2, y_dims, NPY_FLOAT64);
    PyArrayObject* X = (PyArrayObject*)PyArray_SimpleNew(2, x_dims, NPY_FLOAT64);
    if (!Y || !X) {
        Py_XDECREF(Y); Py_XDECREF(X);
        Py_DECREF(Ad_seq); Py_DECREF(Bd_seq); Py_DECREF(C);
        Py_DECREF(D);      Py_DECREF(U);      Py_DECREF(X0);
        return NULL;
    }

    const double* Ad_ptr = (const double*)PyArray_DATA(Ad_seq);
    const double* Bd_ptr = (const double*)PyArray_DATA(Bd_seq);
    const double* C_ptr  = (const double*)PyArray_DATA(C);
    const double* D_ptr  = (const double*)PyArray_DATA(D);
    const double* U_ptr  = (const double*)PyArray_DATA(U);
    const double* X0_ptr = (const double*)PyArray_DATA(X0);
    double* Y_ptr = (double*)PyArray_DATA(Y);
    double* X_ptr = (double*)PyArray_DATA(X);

    double* x_curr = (double*)malloc((size_t)(n > 0 ? n : 1) * sizeof(double));
    double* x_next = (double*)malloc((size_t)(n > 0 ? n : 1) * sizeof(double));
    if (!x_curr || !x_next) {
        free(x_curr); free(x_next);
        Py_DECREF(Y); Py_DECREF(X);
        Py_DECREF(Ad_seq); Py_DECREF(Bd_seq); Py_DECREF(C);
        Py_DECREF(D);      Py_DECREF(U);      Py_DECREF(X0);
        return PyErr_NoMemory();
    }

    if (n > 0) {
        memcpy(x_curr, X0_ptr, (size_t)n * sizeof(double));
    }

    npy_intp nn = n * n;
    npy_intp nm = n * m;

    for (npy_intp k = 0; k < N; ++k) {
        for (npy_intp i = 0; i < n; ++i) {
            X_ptr[i * N + k] = x_curr[i];
        }

        for (npy_intp i = 0; i < p; ++i) {
            double acc = 0.0;
            const double* C_row = C_ptr + i * n;
            for (npy_intp j = 0; j < n; ++j) {
                acc += C_row[j] * x_curr[j];
            }
            const double* D_row = D_ptr + i * m;
            for (npy_intp j = 0; j < m; ++j) {
                acc += D_row[j] * U_ptr[j * N + k];
            }
            Y_ptr[i * N + k] = acc;
        }

        if (k + 1 < N && n > 0) {
            const double* Ad_k = Ad_ptr + k * nn;
            const double* Bd_k = Bd_ptr + k * nm;
            for (npy_intp i = 0; i < n; ++i) {
                double acc = 0.0;
                const double* Ad_row = Ad_k + i * n;
                for (npy_intp j = 0; j < n; ++j) {
                    acc += Ad_row[j] * x_curr[j];
                }
                const double* Bd_row = Bd_k + i * m;
                for (npy_intp j = 0; j < m; ++j) {
                    acc += Bd_row[j] * U_ptr[j * N + k];
                }
                x_next[i] = acc;
            }
            memcpy(x_curr, x_next, (size_t)n * sizeof(double));
        }
    }

    free(x_curr);
    free(x_next);
    Py_DECREF(Ad_seq); Py_DECREF(Bd_seq); Py_DECREF(C);
    Py_DECREF(D);      Py_DECREF(U);      Py_DECREF(X0);

    PyObject* res = PyTuple_New(2);
    PyTuple_SET_ITEM(res, 0, (PyObject*)Y);
    PyTuple_SET_ITEM(res, 1, (PyObject*)X);
    return res;
}

static PyMethodDef LtiSimMethods[] = {
    {"simulate_discrete_ss", simulate_discrete_ss, METH_VARARGS,
     "Simulate discrete-time state-space system."},
    {"simulate_tv_ss", simulate_tv_ss, METH_VARARGS,
     "Simulate time-varying / variable-dt discrete-time state-space system."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef ltisimmodule = {
    PyModuleDef_HEAD_INIT,
    "lti_sim",
    NULL,
    -1,
    LtiSimMethods
};

PyMODINIT_FUNC PyInit_lti_sim(void) {
    import_array();
    return PyModule_Create(&ltisimmodule);
}
